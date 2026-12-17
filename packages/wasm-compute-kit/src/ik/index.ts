/** Whole-body IK in WebAssembly (the ik crate): weighted tasks (point, orientation, pose, aim,
 * two-bone relative holds) over a skeleton's joints (hinge, hinge+twist, ball, free root), with
 * joint limits, self-contact spheres and planes as elastic inequalities -- frax.ik's method
 * (differential IK, one small QP per step, always feasible), built for game characters.
 *
 * Use: one IkSkeleton per rig, one IkBody per character. Each frame write the animated pose into
 * `body.locals` (7 per bone: px py pz qx qy qz qw, the bones' local transforms) and `body.base`
 * (the skeleton root's parent frame, in whatever space the targets are in -- keep it near the
 * character: f64 inside, but three's matrices are f32), add this frame's tasks, `solve()`, and
 * copy `body.out` (7 per joint) back onto the joint bones. The IK offset persists across frames,
 * so one step per frame tracks moving targets; the posture term eases it back to the animation. */

import { IK_WASM_BASE64, IK_WASM_SHA } from "./ik.wasm";

export const IK_ABI = 1;

export interface IkExports {
  memory: WebAssembly.Memory;
  ik_abi(): number;
  ik_alloc(size: number, align: number): number;
  ik_free(ptr: number, size: number, align: number): void;
  ik_skel_new(nb: number, parents: number, bind: number): number;
  ik_skel_joint(s: number, bone: number, spec: number, limited: number): number;
  ik_skel_sphere(s: number, bone: number, cx: number, cy: number, cz: number, r: number, mask: number): number;
  ik_skel_pair(s: number, i: number, j: number): number;
  ik_skel_finish(s: number): number;
  ik_skel_release(s: number): void;
  ik_skel_ndof(s: number): number;
  ik_skel_njoints(s: number): number;
  ik_skel_joint_bone(s: number, j: number): number;
  ik_body_new(s: number): number;
  ik_body_free(b: number): void;
  ik_body_params(b: number, p: number): void;
  ik_body_pose(b: number, base: number, locals: number): void;
  ik_body_reset(b: number): void;
  ik_body_solve(b: number, n: number, recs: number, steps: number): number;
  ik_body_out(b: number): number;
  ik_body_stats(b: number, out: number): void;
  ik_body_world(b: number, out: number): void;
  ik_fixture_humanoid(limits: number, locals: number, bones: number, nb: number): number;
}

export interface IkModule { readonly exports: IkExports; readonly sha: string }

let cached: IkModule | null = null;
let module_: WebAssembly.Module | null = null;

function bytes(): Uint8Array {
  if (typeof atob === "function") {
    const s = atob(IK_WASM_BASE64), b = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) b[i] = s.charCodeAt(i);
    return b;
  }
  return new Uint8Array((globalThis as any).Buffer.from(IK_WASM_BASE64, "base64"));
}

function wrap(inst: WebAssembly.Instance): IkModule {
  const ex = inst.exports as unknown as IkExports;
  const abi = ex.ik_abi();
  if (abi !== IK_ABI) throw new Error(`ik: ABI ${abi}, loader expects ${IK_ABI} (rebuild: scripts/build-ik.sh)`);
  return { exports: ex, sha: IK_WASM_SHA };
}

export function ikSupported(): boolean {
  try { return typeof WebAssembly === "object" && WebAssembly.validate(bytes() as BufferSource); } catch { return false; }
}
export function loadIkSync(): IkModule {
  if (cached) return cached;
  module_ ??= new WebAssembly.Module(bytes() as BufferSource);
  return (cached = wrap(new WebAssembly.Instance(module_, {})));
}
export async function loadIk(): Promise<IkModule> {
  if (cached) return cached;
  module_ ??= await WebAssembly.compile(bytes() as BufferSource);
  return (cached ??= wrap(await WebAssembly.instantiate(module_, {})));
}

// ---------------------------------------------------------------------------------------------

/** [x, y, z] (any array-like: plain arrays, typed arrays) or a three.js-style {x, y, z}. */
export type Vec3 = ArrayLike<number> | { x: number; y: number; z: number };
/** [x, y, z, w] or {x, y, z, w}. */
export type Quat = ArrayLike<number> | { x: number; y: number; z: number; w: number };

const vx = (v: Vec3, i: number): number => ("x" in v ? (v as any)["xyz"[i]!] : (v as ArrayLike<number>)[i]!);
const qx = (q: Quat, i: number): number => ("x" in q ? (q as any)["xyzw"[i]!] : (q as ArrayLike<number>)[i]!);

export type JointKind = "hinge" | "hingeTwist" | "ball" | "free";
const KIND: Record<JointKind, number> = { hinge: 0, hingeTwist: 1, ball: 2, free: 3 };

/** A joint the solver may move (axes in the bone's local frame, angles in radians off bind).
 *   hinge       about `a`; `lim1` = its range
 *   hingeTwist  hinge about `a`, then twist about the bone line `b`; `lim1` hinge, `lim2` twist
 *   ball        twist about `b` in `lim1`; swing inside an ellipse of radii `swing` about `a` and
 *               b x a, centred at `lim2`
 *   free        a root: 3 rotations + 3 translations (parent frame)
 * `stiffness` weighs the pull back to the animation (relative; Params.postureWeight scales all).
 * `limitFrom: "anim"` measures the limits off the animated pose instead of the bind: how far the IK
 * may move the joint (a spine or shoulder blade that lends a little, whatever the clip does). */
export interface JointSpec {
  bone: number;
  kind: JointKind;
  a?: Vec3;
  b?: Vec3;
  lim1?: readonly [number, number];
  lim2?: readonly [number, number];
  swing?: readonly [number, number];
  limited?: boolean;
  limitFrom?: "bind" | "anim";
  stiffness?: number;
}

/** A self-contact sphere on a bone (centre in the bone's frame). `mask` selects which planes it meets. */
export interface SphereSpec { bone: number; c: Vec3; r: number; mask?: number }

export interface IkParams {
  reg: number; damping: number; maxStep: number; limitGain: number; limitMargin: number; contactMargin: number;
  contactGain: number; penalty: number; postureGain: number; qpIters: number; qpTol: number; retries: number;
  postureWeight: number; violTol: number;
}
export const DEFAULT_PARAMS: IkParams = {
  reg: 1e-9, damping: 1e-5, maxStep: 0.6, limitGain: 0.9, limitMargin: 0.25, contactMargin: 0.05, contactGain: 0.9,
  penalty: 1e3, postureGain: 0.15, qpIters: 30, qpTol: 1e-10, retries: 3, postureWeight: 2e-4, violTol: 2e-3,
};

export interface IkStats { cost0: number; cost: number; rows: number; qpIters: number; steps: number; retries: number; maxStep: number; unconverged: number }

/** Scratch f64 buffer in wasm memory that survives memory growth (views are rebuilt on demand). */
class Buf {
  readonly ptr: number;
  private view: Float64Array | null = null;
  constructor(private readonly ex: IkExports, readonly len: number) { this.ptr = ex.ik_alloc(Math.max(1, len) * 8, 8); }
  get f(): Float64Array {
    if (!this.view || this.view.buffer !== this.ex.memory.buffer) this.view = new Float64Array(this.ex.memory.buffer, this.ptr, this.len);
    return this.view;
  }
  free() { this.ex.ik_free(this.ptr, Math.max(1, this.len) * 8, 8); }
}

export class IkSkeleton {
  readonly ptr: number;
  readonly nbones: number;
  readonly ndof: number;
  readonly njoints: number;
  /** The bone each joint index drives (joints are ordered by bone). */
  readonly jointBones: Int32Array;
  /** Joint index per bone, -1 where no joint. */
  readonly boneJoint: Int32Array;

  constructor(readonly mod: IkModule, parents: ArrayLike<number>, bind: ArrayLike<number>, joints: readonly JointSpec[],
              spheres: readonly SphereSpec[] = [], pairs: readonly (readonly [number, number])[] = []) {
    const ex = mod.exports, nb = parents.length;
    const pb = new Buf(ex, nb), bb = new Buf(ex, nb * 4), spec = new Buf(ex, 14);
    try {
      pb.f.set(Array.from(parents));
      bb.f.set(Array.from(bind));
      const s = ex.ik_skel_new(nb, pb.ptr, bb.ptr);
      if (!s) throw new Error("ik: bad skeleton (every parent must come before its child)");
      for (const j of joints) {
        const a = j.a ?? [1, 0, 0], b = j.b ?? [0, 1, 0], l1 = j.lim1 ?? [0, 0], l2 = j.lim2 ?? [0, 0], sw = j.swing ?? [0, 0];
        spec.f.set([KIND[j.kind], vx(a, 0), vx(a, 1), vx(a, 2), vx(b, 0), vx(b, 1), vx(b, 2), l1[0], l1[1], l2[0], l2[1], sw[0], sw[1], j.stiffness ?? 1]);
        const r = ex.ik_skel_joint(s, j.bone, spec.ptr, j.limited === false || !(j.lim1 || j.lim2 || j.swing) ? 0 : j.limitFrom === "anim" ? 2 : 1);
        if (r < 0) throw new Error(`ik: joint on bone ${j.bone} rejected (${r})`);
      }
      for (const sp of spheres) {
        if (ex.ik_skel_sphere(s, sp.bone, vx(sp.c, 0), vx(sp.c, 1), vx(sp.c, 2), sp.r, sp.mask ?? 1) < 0) throw new Error(`ik: sphere on bone ${sp.bone}`);
      }
      for (const [i, k] of pairs) if (ex.ik_skel_pair(s, i, k) < 0) throw new Error(`ik: pair ${i}-${k}`);
      this.ptr = ex.ik_skel_finish(s);
      if (!this.ptr) throw new Error("ik: skeleton finish failed");
    } finally { pb.free(); bb.free(); spec.free(); }
    this.nbones = nb;
    this.ndof = ex.ik_skel_ndof(this.ptr);
    this.njoints = ex.ik_skel_njoints(this.ptr);
    this.jointBones = new Int32Array(this.njoints);
    this.boneJoint = new Int32Array(nb).fill(-1);
    for (let j = 0; j < this.njoints; j++) { const b = ex.ik_skel_joint_bone(this.ptr, j); this.jointBones[j] = b; this.boneJoint[b] = j; }
  }

  /** Wrap a finished native skeleton pointer (ik_fixture_humanoid). */
  static fromPtr(mod: IkModule, ptr: number, nbones: number): IkSkeleton {
    const s = Object.create(IkSkeleton.prototype) as IkSkeleton;
    const ex = mod.exports, nj = ex.ik_skel_njoints(ptr);
    const jb = new Int32Array(nj), bj = new Int32Array(nbones).fill(-1);
    for (let j = 0; j < nj; j++) { const b = ex.ik_skel_joint_bone(ptr, j); jb[j] = b; bj[b] = j; }
    Object.assign(s, { mod, ptr, nbones, ndof: ex.ik_skel_ndof(ptr), njoints: nj, jointBones: jb, boneJoint: bj });
    return s;
  }

  release() { this.mod.exports.ik_skel_release(this.ptr); }
}

const REC = 20;
const K_POINT = 0, K_ORIENT = 1, K_POSE = 2, K_AIM_AT = 3, K_AIM_DIR = 4, K_PLANE = 5, K_REL = 6;

export interface TaskOpts { w?: number; wr?: number; gain?: number }

export class IkBody {
  readonly ptr: number;
  private readonly ex: IkExports;
  private readonly baseBuf: Buf;
  private readonly localsBuf: Buf;
  private recs: Buf;
  private nrec = 0;
  private readonly statsBuf: Buf;
  private readonly paramBuf: Buf;
  private outView: Float64Array | null = null;
  private worldBuf: Buf | null = null;

  constructor(readonly skel: IkSkeleton, params: Partial<IkParams> = {}) {
    this.ex = skel.mod.exports;
    this.ptr = this.ex.ik_body_new(skel.ptr);
    this.baseBuf = new Buf(this.ex, 7);
    this.baseBuf.f.set([0, 0, 0, 0, 0, 0, 1]);
    this.localsBuf = new Buf(this.ex, skel.nbones * 7);
    this.recs = new Buf(this.ex, 16 * REC);
    this.statsBuf = new Buf(this.ex, 8);
    this.paramBuf = new Buf(this.ex, 14);
    this.setParams(params);
  }

  setParams(p: Partial<IkParams>) {
    const q = { ...DEFAULT_PARAMS, ...p };
    this.paramBuf.f.set([q.reg, q.damping, q.maxStep, q.limitGain, q.limitMargin, q.contactMargin, q.contactGain, q.penalty,
                         q.postureGain, q.qpIters, q.qpTol, q.retries, q.postureWeight, q.violTol]);
    this.ex.ik_body_params(this.ptr, this.paramBuf.ptr);
  }

  /** The skeleton root's parent frame: px py pz qx qy qz qw (write, then solve). */
  get base(): Float64Array { return this.baseBuf.f; }
  /** Animated local pose, 7 per bone (write, then solve). */
  get locals(): Float64Array { return this.localsBuf.f; }

  /** Drop the IK offset: the next solve starts from the animation. */
  reset() { this.ex.ik_body_reset(this.ptr); }

  private rec(kind: number, bone: number, o: TaskOpts = {}): Float64Array {
    if (this.nrec * REC >= this.recs.len) {
      const bigger = new Buf(this.ex, this.recs.len * 2);
      bigger.f.set(this.recs.f);
      this.recs.free();
      this.recs = bigger;
    }
    const f = this.recs.f, off = this.nrec++ * REC;
    const r = f.subarray(off, off + REC);
    r.fill(0);
    r[0] = kind; r[1] = bone; r[2] = o.w ?? 1; r[3] = o.wr ?? 1; r[4] = o.gain ?? 1; r[17] = 1;
    return r;
  }

  /** Point `local` (bone frame) of `bone` to `target`. */
  point(bone: number, target: Vec3, local: Vec3 = [0, 0, 0], o?: TaskOpts) {
    const r = this.rec(K_POINT, bone, o);
    r[5] = vx(local, 0); r[6] = vx(local, 1); r[7] = vx(local, 2);
    r[11] = vx(target, 0); r[12] = vx(target, 1); r[13] = vx(target, 2);
  }
  /** The bone's world rotation to `q`. */
  orient(bone: number, q: Quat, o?: TaskOpts) {
    const r = this.rec(K_ORIENT, bone, o);
    r[14] = qx(q, 0); r[15] = qx(q, 1); r[16] = qx(q, 2); r[17] = qx(q, 3);
  }
  /** point + orient in one record (w for position, wr for rotation). */
  pose(bone: number, target: Vec3, q: Quat, local: Vec3 = [0, 0, 0], o?: TaskOpts) {
    const r = this.rec(K_POSE, bone, o);
    r[5] = vx(local, 0); r[6] = vx(local, 1); r[7] = vx(local, 2);
    r[11] = vx(target, 0); r[12] = vx(target, 1); r[13] = vx(target, 2);
    r[14] = qx(q, 0); r[15] = qx(q, 1); r[16] = qx(q, 2); r[17] = qx(q, 3);
  }
  /** Turn the bone so its local direction `dir` points from its local point `origin` at `target`. */
  aimAt(bone: number, dir: Vec3, target: Vec3, origin: Vec3 = [0, 0, 0], o?: TaskOpts) {
    const r = this.rec(K_AIM_AT, bone, o);
    r[5] = vx(origin, 0); r[6] = vx(origin, 1); r[7] = vx(origin, 2);
    r[8] = vx(dir, 0); r[9] = vx(dir, 1); r[10] = vx(dir, 2);
    r[11] = vx(target, 0); r[12] = vx(target, 1); r[13] = vx(target, 2);
  }
  /** Turn the bone so its local direction `dir` runs along world direction `worldDir`. */
  aimDir(bone: number, dir: Vec3, worldDir: Vec3, o?: TaskOpts) {
    const r = this.rec(K_AIM_DIR, bone, o);
    r[8] = vx(dir, 0); r[9] = vx(dir, 1); r[10] = vx(dir, 2);
    r[11] = vx(worldDir, 0); r[12] = vx(worldDir, 1); r[13] = vx(worldDir, 2);
  }
  /** Keep spheres with (mask & sphere.mask) on the + side of the plane n.x = offset (a floor, a wall). */
  plane(normal: Vec3, offset: number, mask: number, o?: { gain?: number }) {
    const r = this.rec(K_PLANE, 0, { gain: o?.gain });
    r[11] = vx(normal, 0); r[12] = vx(normal, 1); r[13] = vx(normal, 2);
    r[18] = offset; r[19] = mask;
  }
  /** A hold between two bones: point `localA` of boneA meets point `localB` of boneB (weight w);
   * with `q` (wr > 0) also boneB's rotation = boneA's * q. Two hands on one sword: boneA = the
   * leading hand (placed by its own pose task), localA = where the second grip sits on the weapon
   * in that hand's frame. */
  rel(boneA: number, localA: Vec3, boneB: number, localB: Vec3, q?: Quat, o: TaskOpts = {}) {
    const r = this.rec(K_REL, boneA, { w: o.w, wr: q ? (o.wr ?? 1) : 0, gain: o.gain });
    r[5] = vx(localA, 0); r[6] = vx(localA, 1); r[7] = vx(localA, 2);
    r[8] = vx(localB, 0); r[9] = vx(localB, 1); r[10] = vx(localB, 2);
    if (q) { r[14] = qx(q, 0); r[15] = qx(q, 1); r[16] = qx(q, 2); r[17] = qx(q, 3); }
    r[18] = boneB;
  }

  /** Drop this frame's tasks without solving. */
  clearTasks() { this.nrec = 0; }

  /** Pose (from `locals`/`base`), run up to `steps` IK steps on the tasks added since the last
   * solve, clear them, and return `out`: 7 per joint (local px py pz qx qy qz qw for skel.jointBones[j]). */
  solve(steps = 1): Float64Array {
    this.ex.ik_body_pose(this.ptr, this.baseBuf.ptr, this.localsBuf.ptr);
    this.ex.ik_body_solve(this.ptr, this.nrec, this.recs.ptr, steps);
    this.nrec = 0;
    return this.out;
  }

  get out(): Float64Array {
    const buf = this.ex.memory.buffer;
    if (!this.outView || this.outView.buffer !== buf) this.outView = new Float64Array(buf, this.ex.ik_body_out(this.ptr), this.skel.njoints * 7);
    return this.outView;
  }

  stats(): IkStats {
    this.ex.ik_body_stats(this.ptr, this.statsBuf.ptr);
    const s = this.statsBuf.f;
    return { cost0: s[0]!, cost: s[1]!, rows: s[2]!, qpIters: s[3]!, steps: s[4]!, retries: s[5]!, maxStep: s[6]!, unconverged: s[7]! };
  }

  /** World pose (7 per bone, in base's space) after the last solve. */
  world(): Float64Array {
    this.worldBuf ??= new Buf(this.ex, this.skel.nbones * 7);
    this.ex.ik_body_world(this.ptr, this.worldBuf.ptr);
    return this.worldBuf.f;
  }

  free() {
    this.ex.ik_body_free(this.ptr);
    for (const b of [this.baseBuf, this.localsBuf, this.recs, this.statsBuf, this.paramBuf]) b.free();
    this.worldBuf?.free();
  }
}

/** The crate's test humanoid (60 dof, 53 bones): skeleton, bind locals and named bones. */
export function fixtureHumanoid(mod: IkModule = loadIkSync(), limits = true) {
  const ex = mod.exports;
  const nbp = ex.ik_alloc(8, 8), bonesP = ex.ik_alloc(22 * 8, 8);
  const probe = ex.ik_fixture_humanoid(limits ? 1 : 0, 0, bonesP, nbp);
  const nb = new Float64Array(ex.memory.buffer, nbp, 1)[0]!;
  ex.ik_skel_release(probe);
  const localsP = ex.ik_alloc(nb * 7 * 8, 8);
  const ptr = ex.ik_fixture_humanoid(limits ? 1 : 0, localsP, bonesP, nbp);
  const locals = new Float64Array(new Float64Array(ex.memory.buffer, localsP, nb * 7));
  const b = Array.from(new Float64Array(ex.memory.buffer, bonesP, 22));
  ex.ik_free(localsP, nb * 7 * 8, 8); ex.ik_free(bonesP, 22 * 8, 8); ex.ik_free(nbp, 8, 8);
  const bones = {
    hips: b[0]!, spine: [b[1]!, b[2]!, b[3]!], neck: b[4]!, head: b[5]!, shoulder: [b[6]!, b[7]!], upper: [b[8]!, b[9]!],
    fore: [b[10]!, b[11]!], hand: [b[12]!, b[13]!], thigh: [b[14]!, b[15]!], shin: [b[16]!, b[17]!], foot: [b[18]!, b[19]!],
  };
  return { skel: IkSkeleton.fromPtr(mod, ptr, nb), locals, bones };
}
