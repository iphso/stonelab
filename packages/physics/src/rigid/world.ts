// Rigid bodies by Augmented Vertex Block Descent (Giles, Diaz, Yuksel, SIGGRAPH 2025): each body
// is a 6-DOF "vertex", a step minimises inertia + constraint energy by block coordinate descent
// (one 6x6 solve per body per iteration, bodies of one colour in parallel), and the constraints are
// augmented-Lagrangian: a penalty k that ramps while a constraint is violated and a multiplier
// lambda that carries the force, both warm-started across steps. Hard contact with friction, high
// mass ratios and tall stacks without the many iterations sequential impulses or XPBD need.
//
// This is the reference: doubles, absolute world metres, one thread. Its order of work is the
// contract the ports follow -- bodies grouped by colour (a greedy colouring of the contact graph),
// a colour's bodies independent, all dual updates after each sweep -- so a WGSL dispatch per
// colour, or a WASM island, does the same arithmetic.
//
// Collision runs on wasm-compute-kit's collide module: its BVH broad phase mirrors every body (and
// the static world's analytic shapes) and hands out the candidate pairs; between analytic shapes
// (sphere, box, capsule; a static box, plane or height field) its manifolds are the contacts --
// at most four points per pair with stable feature ids, the warm-start keys. A pair involving a
// field (Loom's rocks and wood are distance programs) keeps sample spheres against signed
// distance (shapes.ts), both ways per pair, as does a body against a static field.
import { CollisionWorld, CONTACT_STRIDE, loadCollide, loadCollideSync, SENSOR, STATIC, type CollideModule, type Handle } from "wasm-compute-kit/collide";
import { rotate, rotateBy, rotateInv, rotationBetween, solve6, worldInertia } from "./math";
import type { Shape } from "./shapes";

/** An analytic static shape (world frame) for the collision module's manifolds. */
export type StaticShape =
  | { kind: "box"; half: readonly [number, number, number]; position: readonly [number, number, number]; rotation?: readonly [number, number, number, number] }
  /** nx x nz heights (row-major by z), spacing dx, dz, from `origin` (its (0, 0) corner); NaN: a hole. */
  | { kind: "heightfield"; nx: number; nz: number; dx: number; dz: number; heights: ArrayLike<number>; origin: readonly [number, number, number] }
  /** Triangles (indices into xyz vertices) at a pose. */
  | { kind: "trimesh"; vertices: ArrayLike<number>; indices: ArrayLike<number>; position?: readonly [number, number, number]; rotation?: readonly [number, number, number, number] };

export interface StaticField {
  /** Signed distance at world p, outward unit gradient into g; Infinity where it has nothing. */
  sdf(x: number, y: number, z: number, g: Float64Array): number;
  /** Friction coefficient of the surface. */
  friction?: number;
  /**
   * The same surface as an analytic shape: analytic bodies then take collide's manifolds against
   * it (field bodies still sample the sdf). Read when the field is first seen in `statics`.
   */
  shape?: StaticShape;
}

/** Load the collision module asynchronously (a host that would rather not compile it synchronously
 * on its main thread calls this first; RigidWorld's constructor then finds it loaded). */
export function loadRigid(): Promise<CollideModule> { return loadCollide(); }

export interface BodyDesc {
  shape: Shape;
  /** kg/m^3; 0 makes a static body. */
  density?: number;
  position: [number, number, number];
  rotation?: [number, number, number, number];
  velocity?: [number, number, number];
  spin?: [number, number, number];
  friction?: number;
}

export class Body {
  readonly p = new Float64Array(3);
  readonly q = new Float64Array([0, 0, 0, 1]);
  readonly v = new Float64Array(3);
  readonly w = new Float64Array(3);
  readonly mass: number;
  readonly inertia: [number, number, number];
  friction: number;
  /** Start of step, inertial target, last step's velocity (the adaptive warm start). */
  readonly p0 = new Float64Array(3); readonly q0 = new Float64Array(4);
  readonly py = new Float64Array(3); readonly qy = new Float64Array(4);
  readonly vPrev = new Float64Array(3);
  colour = -1;
  readonly contacts: Contact[] = [];
  /** External force and torque (world, about the centre of mass) for the next step; cleared by it. */
  readonly force = new Float64Array(3);
  readonly torque = new Float64Array(3);
  /** Asleep: still, out of the solve (a static body to the others) until something wakes it. */
  asleep = false;
  stillFor = 0;
  /** Host data (Loom: which rock this is). */
  user: unknown = null;
  constructor(readonly id: number, readonly shape: Shape, density: number, friction: number) {
    this.mass = density * shape.volume;
    this.inertia = [density * shape.inertia[0], density * shape.inertia[1], density * shape.inertia[2]];
    this.friction = friction;
  }
  get dynamic(): boolean { return this.mass > 0; }
  /** In this step's solve. */
  get active(): boolean { return this.mass > 0 && !this.asleep; }

  wake(): void { this.asleep = false; this.stillFor = 0; }

  /** Add a force (N) at world point p (its torque about the centre of mass with it). Wakes the body: a loaded body stays awake. */
  applyForce(fx: number, fy: number, fz: number, px: number, py: number, pz: number): void {
    if (!this.dynamic) return;
    if (this.asleep) this.wake();
    const rx = px - this.p[0]!, ry = py - this.p[1]!, rz = pz - this.p[2]!;
    this.force[0] = this.force[0]! + fx; this.force[1] = this.force[1]! + fy; this.force[2] = this.force[2]! + fz;
    this.torque[0] = this.torque[0]! + ry * fz - rz * fy;
    this.torque[1] = this.torque[1]! + rz * fx - rx * fz;
    this.torque[2] = this.torque[2]! + rx * fy - ry * fx;
  }

  /** An impulse (N s) at world point p: velocity and spin change now. Wakes the body. */
  applyImpulse(jx: number, jy: number, jz: number, px: number, py: number, pz: number): void {
    if (!this.dynamic) return;
    this.wake();
    this.v[0] = this.v[0]! + jx / this.mass; this.v[1] = this.v[1]! + jy / this.mass; this.v[2] = this.v[2]! + jz / this.mass;
    const rx = px - this.p[0]!, ry = py - this.p[1]!, rz = pz - this.p[2]!;
    // spin += I_world^-1 (r x J), in the body frame: R diag(1/I) R^T
    rotateInv(this.q, 0, ry * jz - rz * jy, rz * jx - rx * jz, rx * jy - ry * jx, _t);
    rotate(this.q, 0, _t[0]! / this.inertia[0], _t[1]! / this.inertia[1], _t[2]! / this.inertia[2], _t);
    this.w[0] = this.w[0]! + _t[0]!; this.w[1] = this.w[1]! + _t[1]!; this.w[2] = this.w[2]! + _t[2]!;
  }

  /** Velocity of the body's material at world point p into out. */
  velocityAt(px: number, py: number, pz: number, out: Float64Array): void {
    const rx = px - this.p[0]!, ry = py - this.p[1]!, rz = pz - this.p[2]!, w = this.w;
    out[0] = this.v[0]! + w[1]! * rz - w[2]! * ry;
    out[1] = this.v[1]! + w[2]! * rx - w[0]! * rz;
    out[2] = this.v[2]! + w[0]! * ry - w[1]! * rx;
  }
}
const _t = new Float64Array(3);

/** One contact point: three rows (normal, two tangents), body a against body b or the static world (b null). */
export class Contact {
  /** Normal from b toward a, tangents; world frame, fixed over the step. */
  readonly n = new Float64Array(3); readonly t1 = new Float64Array(3); readonly t2 = new Float64Array(3);
  /** Anchors (the surface points, for the friction rows): in a's frame; in b's frame, or world for the static world. */
  readonly ra = new Float64Array(3); readonly rb = new Float64Array(3);
  /**
   * The normal row's anchors: each surface point moved in by its shape's rounding (a sphere's or
   * capsule's radius, a sample sphere's) onto the core -- the centre, the axis, the sample's centre
   * -- with `rad` the radii's sum. A rolling ball's surface point climbs r (1 - cos(w h)) over a step;
   * its centre does not, so the normal row on cores does not sink it.
   */
  readonly ka = new Float64Array(3); readonly kb = new Float64Array(3);
  rad = 0;
  /** Row values at the start of the step (normal: the gap). */
  readonly C0 = new Float64Array(3);
  readonly k = new Float64Array(3);
  readonly lambda = new Float64Array(3);
  readonly C = new Float64Array(3);
  friction = 0.5;
  /** Mass scale for the penalty bounds and ramp. */
  mEff = 1;
  stick = false;
  constructor(readonly a: Body, readonly b: Body | null, readonly key: string) {}
}

export interface RigidOptions {
  gravity?: [number, number, number];
  iterations?: number;
  /** Stabilisation: the share of an existing penetration NOT corrected per step (paper's alpha). */
  alpha?: number;
  /** Penalty ramp per metre of violation, per kg of effective mass. */
  beta?: number;
  /** Warm-start decay of penalty and multiplier. */
  gamma?: number;
  /** Contacts are made this far apart (m) besides each body's motion over the step. */
  margin?: number;
  /** A new contact's penalty, in units of its effective mass / h^2 (its body's own inertial stiffness). */
  kStart?: number;
  /** A body slower than this (m/s, and rad/s x its radius) for sleepAfter seconds sleeps; 0 never. */
  sleepSpeed?: number;
  sleepAfter?: number;
  /** The collision module (default: loadCollideSync(), cached after the first). */
  collide?: CollideModule;
  /** Centre of the broad phase's f32 frame (put it at the region's centre). */
  origin?: [number, number, number];
  /** Broad-phase fat-box pad (m): a collider re-enters its tree after moving this far. */
  fatMargin?: number;
}

const BODY = 1, WORLD = 2;
interface Reg { h: Handle; idx: number; analytic: boolean; shape: number; key: Shape }
interface StaticReg { h: Handle; idx: number; shape: number }
interface Guard { pts: number[] }

const K_MIN = 1, K_MAX = 1e10;
const _g = new Float64Array(3), _a = new Float64Array(3), _b = new Float64Array(3), _c = new Float64Array(3);
const _k = new Float64Array(3), _s = new Float64Array(3), _o = new Float64Array(3), _p = new Float64Array(3);
const _A = new Float64Array(36), _rhs = new Float64Array(6), _I = new Float64Array(9), _J = new Float64Array(6);

export class RigidWorld {
  readonly bodies: Body[] = [];
  readonly statics: StaticField[] = [];
  readonly gravity: [number, number, number];
  iterations: number;
  alpha: number; beta: number; gamma: number; margin: number; kStart: number; sleepSpeed: number; sleepAfter: number;
  private h2 = 1 / 3600;
  /** Hull pairs: collide's manifold plus off-normal samples (default), the manifold only, or samples only (as fields). */
  hullContacts: "manifold+samples" | "manifold" | "samples" = "manifold+samples";
  /** Experiment switches. */
  contacts: Contact[] = [];
  colours = 0;
  private nextId = 0;
  private readonly prev = new Map<string, Contact>();
  /** The collision module's world: every body and the static world's analytic shapes. */
  readonly collision: CollisionWorld;
  /** Candidate body pairs of the last step's broad phase (at least one awake), in (lower id, higher id) order. */
  pairs: Array<[Body, Body]> = [];
  private readonly regs = new Map<Body, Reg>();
  private readonly statRegs = new Map<StaticField, StaticReg>();
  /** Collider index -> its body, or the static field it stands for. */
  private readonly byIndex: Array<Body | StaticField | undefined> = [];
  private readonly shapeIds = new Map<Shape, { id: number; refs: number }>();
  private prediction: number;
  private readonly fatMargin: number;
  private hs = new Float64Array(0); private ps = new Float64Array(0); private ds = new Float64Array(0);

  constructor(o: RigidOptions = {}) {
    this.gravity = o.gravity ?? [0, -9.81, 0];
    this.iterations = o.iterations ?? 10;
    this.alpha = o.alpha ?? 0.99; this.beta = o.beta ?? 1e6; this.gamma = o.gamma ?? 0.99;
    this.margin = o.margin ?? 0.01;
    this.kStart = o.kStart ?? 1;
    this.sleepSpeed = o.sleepSpeed ?? 0.05; this.sleepAfter = o.sleepAfter ?? 0.5;
    this.collision = new CollisionWorld(o.collide ?? loadCollideSync(), o.origin ?? [0, 0, 0]);
    // contacts within margin plus each body's motion over the step (speculative: |v h| per collider)
    this.prediction = this.margin;
    this.fatMargin = o.fatMargin ?? 0.1;
    this.collision.params(this.fatMargin, this.prediction);
    this.collision.speculative(true);
  }

  add(d: BodyDesc): Body {
    const b = new Body(this.nextId++, d.shape, d.density ?? 1000, d.friction ?? 0.5);
    b.p.set(d.position); if (d.rotation) b.q.set(d.rotation);
    if (d.velocity) b.v.set(d.velocity); if (d.spin) b.w.set(d.spin);
    this.bodies.push(b);
    this.register(b);
    return b;
  }

  remove(b: Body): void {
    const i = this.bodies.indexOf(b);
    if (i >= 0) this.bodies.splice(i, 1);
    this.unregister(b);
  }

  /** Release the collision module's memory (the world is unusable after). */
  dispose(): void { this.collision.dispose(); }

  step(h: number): void {
    this.h2 = h * h;
    const g = this.gravity, h2 = h * h, gl2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
    this.collide(h);
    this.colour();
    // inertial targets (gravity and external forces) and the initial guess (as much gravity as the body felt last step)
    for (const b of this.bodies) {
      if (!b.active) continue;
      b.p0.set(b.p); b.q0.set(b.q);
      for (let i = 0; i < 3; i++) b.py[i] = b.p[i]! + h * b.v[i]! + h2 * (g[i]! + b.force[i]! / b.mass);
      // spin with the torque's change over the step: w + h I^-1 tau (body frame)
      rotateInv(b.q, 0, b.torque[0]!, b.torque[1]!, b.torque[2]!, _a);
      rotate(b.q, 0, _a[0]! / b.inertia[0], _a[1]! / b.inertia[1], _a[2]! / b.inertia[2], _a);
      b.qy.set(b.q); rotateBy(b.qy, 0, (b.w[0]! + h * _a[0]!) * h, (b.w[1]! + h * _a[1]!) * h, (b.w[2]! + h * _a[2]!) * h);
      let aw = 0;
      if (gl2 > 0) {
        aw = ((b.v[0]! - b.vPrev[0]!) * g[0] + (b.v[1]! - b.vPrev[1]!) * g[1] + (b.v[2]! - b.vPrev[2]!) * g[2]) / (h * gl2);
        aw = Math.min(1, Math.max(0, aw));
      }
      for (let i = 0; i < 3; i++) b.p[i] = b.p[i]! + h * b.v[i]! + h2 * (g[i]! * aw + b.force[i]! / b.mass);
      b.q.set(b.qy);
    }
    const order = this.bodies.filter((b) => b.active).sort((x, y) => x.colour - y.colour || x.id - y.id);
    for (let it = 0; it < this.iterations; it++) {
      for (const b of order) this.primal(b, h2);
      for (const c of this.contacts) this.dual(c);
    }
    for (const b of this.bodies) {
      b.force.fill(0); b.torque.fill(0);
      if (!b.active) continue;
      b.vPrev.set(b.v);
      for (let i = 0; i < 3; i++) b.v[i] = (b.p[i]! - b.p0[i]!) / h;
      rotationBetween(b.q, 0, b.q0, 0, _a);
      for (let i = 0; i < 3; i++) b.w[i] = _a[i]! / h;
      // sleep: still for long enough (a body resting on a sleeping one sleeps with it)
      if (this.sleepSpeed > 0) {
        const sp = Math.max(Math.hypot(b.v[0]!, b.v[1]!, b.v[2]!), Math.hypot(b.w[0]!, b.w[1]!, b.w[2]!) * b.shape.radius);
        b.stillFor = sp < this.sleepSpeed ? b.stillFor + h : 0;
      }
    }
    if (this.sleepSpeed > 0) this.sleepIslands();
    // a sticking contact keeps its anchors next step (static friction without drift)
    this.prev.clear();
    for (const c of this.contacts) {
      c.stick = Math.hypot(c.lambda[1]!, c.lambda[2]!) < c.friction * Math.abs(c.lambda[0]!);
      this.prev.set(c.key, c);
    }
  }

  /** Islands (bodies joined by contacts) sleep together, once every body in one has been still long enough. */
  private sleepIslands(): void {
    const seen = new Set<Body>();
    const stack: Body[] = [], island: Body[] = [];
    for (const b of this.bodies) {
      if (!b.active || seen.has(b)) continue;
      island.length = 0; stack.push(b); seen.add(b);
      let still = true;
      while (stack.length) {
        const x = stack.pop()!;
        island.push(x);
        if (x.stillFor < this.sleepAfter) still = false;
        for (const c of x.contacts) {
          const o = c.a === x ? c.b : c.a;
          if (o && o.active && !seen.has(o)) { seen.add(o); stack.push(o); }
        }
      }
      if (!still) continue;
      for (const x of island) { x.asleep = true; x.v.fill(0); x.w.fill(0); x.vPrev.fill(0); }
    }
  }

  // --- collision -------------------------------------------------------------------------------

  // --- the collision module's mirror -----------------------------------------------------------

  private shapeId(sh: Shape, analytic: boolean): number {
    let e = this.shapeIds.get(sh);
    if (!e) {
      const c = this.collision, d = sh.dims ?? [];
      // a field's stand-in is its bounding sphere: the broad phase's, as sweep and prune had it
      const id = !analytic ? c.ball(sh.radius) : sh.kind === "hull" ? c.convex(sh.hull!) : sh.kind === "sphere" ? c.ball(d[0]!) : sh.kind === "box" ? c.cuboid(d[0]!, d[1]!, d[2]!) : c.capsule(d[0]!, d[1]!);
      e = { id, refs: 0 };
      this.shapeIds.set(sh, e);
    }
    e.refs++;
    return e.id;
  }

  private releaseShape(sh: Shape): void {
    const e = this.shapeIds.get(sh);
    if (e && --e.refs === 0) { this.collision.freeShape(e.id); this.shapeIds.delete(sh); }
  }

  private register(b: Body): void {
    if (this.regs.has(b)) return;
    const sh = b.shape;
    const analytic = ((sh.kind === "sphere" || sh.kind === "box" || sh.kind === "capsule") && !!sh.dims) || (sh.kind === "hull" && !!sh.hull);
    const shape = this.shapeId(sh, analytic);
    // fields are sensors (pairs, no manifolds) and never pair with the static world (they sample its sdf)
    const flags = (b.dynamic ? 0 : STATIC) | (analytic ? 0 : SENSOR);
    const h = this.collision.add(shape, [b.p[0]!, b.p[1]!, b.p[2]!, b.q[0]!, b.q[1]!, b.q[2]!, b.q[3]!],
      { mem: BODY, filter: analytic ? BODY | WORLD : BODY, flags });
    const idx = h % 2 ** 32;
    this.regs.set(b, { h, idx, analytic, shape, key: sh });
    this.byIndex[idx] = b;
  }

  private unregister(b: Body): void {
    const r = this.regs.get(b);
    if (!r) return;
    this.collision.remove(r.h);
    this.byIndex[r.idx] = undefined;
    this.regs.delete(b);
    this.releaseShape(r.key);
  }

  /** Mirror `statics` (a public array hosts push to): analytic shapes in, removed ones out. */
  private syncStatics(): void {
    const c = this.collision;
    for (const f of this.statics) {
      if (!f.shape || this.statRegs.has(f)) continue;
      const s = f.shape;
      let shape: number, pose: number[];
      if (s.kind === "box") {
        shape = c.cuboid(s.half[0], s.half[1], s.half[2]);
        pose = [...s.position, ...(s.rotation ?? [0, 0, 0, 1])];
      } else if (s.kind === "heightfield") {
        shape = c.heightfield(s.nx, s.nz, s.dx, s.dz, s.heights);
        pose = [...s.origin, 0, 0, 0, 1];
      } else {
        shape = c.trimesh(s.vertices, s.indices);
        pose = [...(s.position ?? [0, 0, 0]), ...(s.rotation ?? [0, 0, 0, 1])];
      }
      const h = c.add(shape, pose, { mem: WORLD, filter: BODY, flags: STATIC });
      const idx = h % 2 ** 32;
      this.statRegs.set(f, { h, idx, shape });
      this.byIndex[idx] = f;
    }
    if (this.statRegs.size > 0) {
      for (const [f, r] of this.statRegs) {
        if (this.statics.includes(f)) continue;
        c.remove(r.h); c.freeShape(r.shape);
        this.byIndex[r.idx] = undefined;
        this.statRegs.delete(f);
      }
    }
  }

  /** Bring the mirror up to date: bodies added or removed behind add/remove's back, poses, motions. */
  private mirror(h: number): void {
    for (const b of this.bodies) if (!this.regs.has(b)) this.register(b);
    if (this.regs.size !== this.bodies.length) {
      const live = new Set(this.bodies);
      for (const b of [...this.regs.keys()]) if (!live.has(b)) this.unregister(b);
    }
    this.syncStatics();
    if (this.margin !== this.prediction) { this.prediction = this.margin; this.collision.params(this.fatMargin, this.margin); }
    const n = this.bodies.length;
    if (this.hs.length < n) { this.hs = new Float64Array(n * 2); this.ps = new Float64Array(n * 14); this.ds = new Float64Array(n * 6); }
    const hs = this.hs, ps = this.ps, ds = this.ds;
    for (let i = 0; i < n; i++) {
      const b = this.bodies[i]!;
      hs[i] = this.regs.get(b)!.h;
      ps[i * 7] = b.p[0]!; ps[i * 7 + 1] = b.p[1]!; ps[i * 7 + 2] = b.p[2]!;
      ps[i * 7 + 3] = b.q[0]!; ps[i * 7 + 4] = b.q[1]!; ps[i * 7 + 5] = b.q[2]!; ps[i * 7 + 6] = b.q[3]!;
      // the motion this step may bring (its contacts are made that much further apart)
      // along v, as long as the farthest point's sweep (|v| + |w| r) h: collide's reach is |disp|
      const sv = Math.hypot(b.v[0]!, b.v[1]!, b.v[2]!), sw = sweepOf(b, h);
      if (sw === 0) { ds[i * 3] = ds[i * 3 + 1] = ds[i * 3 + 2] = 0; continue; }
      const k = sv > 0 ? sw / sv : 0;
      ds[i * 3] = sv > 0 ? b.v[0]! * k : 0; ds[i * 3 + 1] = sv > 0 ? b.v[1]! * k : -sw; ds[i * 3 + 2] = sv > 0 ? b.v[2]! * k : 0;
    }
    this.collision.setPoses(hs.subarray(0, n), ps.subarray(0, 7 * n), ds.subarray(0, 3 * n));
  }

  // --- collision -------------------------------------------------------------------------------

  private collide(h: number): void {
    for (const b of this.bodies) b.contacts.length = 0;
    const out: Contact[] = [];
    const reach = (b: Body) => b.shape.radius + this.margin + sweepOf(b, h);
    this.mirror(h);
    this.collision.update();
    const P = this.collision.pairs(), K = this.collision.contacts(), byIndex = this.byIndex;
    // walk pairs and contact points together (points come in pair order): body pairs to sort,
    // a body's manifolds against the static world by body
    const pairs: Array<[Body, Body, number, number, number]> = [];
    const vsStatic = new Map<Body, Array<[StaticField, number, number]>>();
    let k = 0;
    for (let i = 0; i < P.length; i += 3) {
      const ia = P[i]!, ib = P[i + 1]!, k0 = k;
      while (k < K.length && K[k] === ia && K[k + 1] === ib) k += CONTACT_STRIDE;
      const x = byIndex[ia], y = byIndex[ib];
      if (!x || !y) continue;
      if (x instanceof Body && y instanceof Body) {
        if (!x.active && !y.active) continue;
        // (lower id, higher id); the points' collide order kept with a flag: x is collide's a
        if (x.id < y.id) pairs.push([x, y, k0, k, 0]); else pairs.push([y, x, k0, k, 1]);
      } else {
        const [b, f, swap] = x instanceof Body ? [x, y as StaticField, 0] : [y as Body, x as StaticField, 1];
        // (a hull keeps a pair collide found no points for: its samples reach across the step in every
        // direction -- a corner its spin swings sideways -- where collide's sweep looks along v alone)
        if (!b.active || (k === k0 && b.shape.kind !== "hull")) continue;
        let l = vsStatic.get(b);
        if (!l) vsStatic.set(b, (l = []));
        l.push([f, swap ? -k0 - 1 : k0, k]);
      }
    }
    // deterministic order of work: (lower id, higher id), never the broad phase's
    pairs.sort((p, q) => p[0].id - q[0].id || p[1].id - q[1].id);
    this.pairs = pairs.map((p) => [p[0], p[1]]);
    for (const [A, B, k0, k1, flip] of pairs) {
      const m = this.margin + sweepOf(A, h) + sweepOf(B, h);
      const n0 = out.length;
      const hullPair = A.shape.kind === "hull" || B.shape.kind === "hull";
      if (this.regs.get(A)!.analytic && this.regs.get(B)!.analytic && !(hullPair && this.hullContacts === "samples")) {
        // collide's manifold: A is collide's a unless flipped
        this.manifold(A, B, K, k0, k1, flip === 1, m, out);
        // a hull's manifold is its support feature along one normal: a rock landing on a corner gets
        // that corner, not the next one its spin swings down within the step; tipping over the other's
        // ridge meets a face the patch was clipped to. Its samples (both ways) away from the manifold's
        // points catch those
        if (hullPair && this.hullContacts === "manifold+samples") {
          const guard = this.guard(out, n0);
          this.samplesVsBody(A, B, m, out, guard);
          this.samplesVsBody(B, A, m, out, guard);
        }
      } else {
        const dx = A.p[0]! - B.p[0]!, dy = A.p[1]! - B.p[1]!, dz = A.p[2]! - B.p[2]!;
        if (dx * dx + dy * dy + dz * dz > (reach(A) + reach(B)) ** 2) continue;
        // one sphere: only its sample against the other's field (both ways would count it twice)
        const aOne = A.shape.kind === "sphere", bOne = B.shape.kind === "sphere";
        if (!bOne || aOne) this.samplesVsBody(A, B, m, out);
        if (!aOne) this.samplesVsBody(B, A, m, out);
      }
      // touching a sleeper wakes it (it joins this step: its contacts are made now, the order keeps it)
      if (out.length > n0) {
        if (A.dynamic && A.asleep) A.wake();
        if (B.dynamic && B.asleep) B.wake();
      }
    }
    // the static world: each awake body against each static, in order (manifolds for an analytic
    // body against an analytic static, samples otherwise)
    for (const a of this.bodies) {
      if (!a.active) continue;
      const m = this.margin + sweepOf(a, h);
      const analytic = this.regs.get(a)!.analytic, mf = vsStatic.get(a);
      for (let s = 0; s < this.statics.length; s++) {
        const f = this.statics[s]!;
        if (analytic && this.statRegs.has(f)) {
          const e = mf?.find((x) => x[0] === f);
          const n0 = out.length;
          if (e) this.staticManifold(a, f, s, K, e[1] < 0 ? -e[1] - 1 : e[1], e[2], e[1] < 0, m, out);
          // (its samples only where the broad phase paired them, with or without a manifold: the pair's
          // fat boxes cover margin plus the sweep, so a static it left out has nothing within reach)
          if (e && a.shape.kind === "hull" && this.hullContacts !== "manifold") this.samplesVsStatic(a, f, s, m, out, this.guard(out, n0));
        } else this.samplesVsStatic(a, f, s, m, out);
      }
    }
    for (const c of out) {
      c.a.contacts.push(c);
      if (c.b && c.b.active) c.b.contacts.push(c);
    }
    this.contacts = out;
  }

  /**
   * Contacts of a body pair from collide's points K[k0..k1] (normal from collide's b toward its a;
   * `flip`: A is collide's b). The active body is the contact's a; keys carry the feature id.
   */
  private manifold(A: Body, B: Body, K: Float64Array, k0: number, k1: number, flip: boolean, margin: number, out: Contact[]): void {
    const fr = Math.sqrt(A.friction * B.friction);
    // contact a: A if awake, else B (a dynamic body against a resting one is a world contact for it)
    const aIsA = A.active, a = aIsA ? A : B, b = aIsA ? B : A;
    // sign: +1 when the contact's a is collide's a
    const sg = (aIsA !== flip) ? 1 : -1;
    const seen = new Set<number>();
    for (let k = k0; k < k1; k += CONTACT_STRIDE) {
      const d = K[k + 3]!;
      if (!(d < margin)) continue;
      let key = `${a.id}|${b.id}|c${K[k + 2]!}`;
      // (a feature met again in the pair's points: keyed by its place too; a set, so many points stay linear)
      if (seen.has(K[k + 2]!)) key += `#${(k - k0) / CONTACT_STRIDE}`;
      else seen.add(K[k + 2]!);
      const c = this.make(a, b, key, fr);
      if (!c) continue;
      const nx = sg * K[k + 4]!, ny = sg * K[k + 5]!, nz = sg * K[k + 6]!;
      const o = sg > 0 ? 7 : 10, q = sg > 0 ? 10 : 7;
      this.anchor(c, nx, ny, nz, K[k + o]!, K[k + o + 1]!, K[k + o + 2]!, K[k + q]!, K[k + q + 1]!, K[k + q + 2]!, rounding(a.shape), rounding(b.shape));
      out.push(c);
    }
  }

  /** Contacts of a body against an analytic static from collide's points (`swap`: the body is collide's b). */
  private staticManifold(a: Body, f: StaticField, fi: number, K: Float64Array, k0: number, k1: number, swap: boolean, margin: number, out: Contact[]): void {
    const sg = swap ? -1 : 1, o = swap ? 10 : 7, q = swap ? 7 : 10;
    const seen = new Set<number>();
    for (let k = k0; k < k1; k += CONTACT_STRIDE) {
      const d = K[k + 3]!;
      if (!(d < margin)) continue;
      let key = `${a.id}|s${fi}|c${K[k + 2]!}`;
      // (a feature met again in the pair's points: keyed by its place too; a set, so many points stay linear)
      if (seen.has(K[k + 2]!)) key += `#${(k - k0) / CONTACT_STRIDE}`;
      else seen.add(K[k + 2]!);
      const c = this.make(a, null, key, f.friction ?? 0.5);
      if (!c) continue;
      this.anchor(c, sg * K[k + 4]!, sg * K[k + 5]!, sg * K[k + 6]!, K[k + o]!, K[k + o + 1]!, K[k + o + 2]!, K[k + q]!, K[k + q + 1]!, K[k + q + 2]!, rounding(a.shape), 0);
      out.push(c);
    }
  }

  /** a's samples against the static field: contacts with b null, anchors rb in world. */
  /** The world points of out[n0..] (both sides), and how near a sample may come to one before it is the same contact. */
  private guard(out: Contact[], n0: number): Guard {
    const pts: number[] = [];
    for (let i = n0; i < out.length; i++) {
      this.cores(out[i]!, _a, _b);
      pts.push(_a[0]!, _a[1]!, _a[2]!, _b[0]!, _b[1]!, _b[2]!);
    }
    return { pts };
  }

  private static near(g: Guard, x: number, y: number, z: number, tol: number): boolean {
    const t2 = tol * tol, p = g.pts;
    for (let i = 0; i < p.length; i += 3) if ((p[i]! - x) ** 2 + (p[i + 1]! - y) ** 2 + (p[i + 2]! - z) ** 2 < t2) return true;
    return false;
  }

  private samplesVsStatic(a: Body, f: StaticField, fi: number, margin: number, out: Contact[], guard?: Guard): void {
    const S = a.shape.samples, tag = guard ? "x" : "", tol = 0.15 * a.shape.radius;
    for (let s = 0; s < S.length; s += 4) {
      rotate(a.q, 0, S[s]!, S[s + 1]!, S[s + 2]!, _a);
      const wx = a.p[0]! + _a[0]!, wy = a.p[1]! + _a[1]!, wz = a.p[2]! + _a[2]!, r = S[s + 3]!;
      const d = f.sdf(wx, wy, wz, _g) - r;
      if (!(d < margin)) continue;
      if (guard && RigidWorld.near(guard, wx, wy, wz, tol)) continue;
      const c = this.make(a, null, `${a.id}|s${fi}|${tag}${s}`, f.friction ?? 0.5);
      if (!c) continue;
      const nx = _g[0]!, ny = _g[1]!, nz = _g[2]!;
      // the point on a's surface, and on the field's (d along -n)
      const pax = wx - nx * r, pay = wy - ny * r, paz = wz - nz * r;
      this.anchor(c, nx, ny, nz, pax, pay, paz, pax - nx * d, pay - ny * d, paz - nz * d, r, 0);
      out.push(c);
    }
  }

  /** a's samples against b's field: n from b toward a. */
  /**
   * a's samples against b's field: n from b toward a. `guard` (a manifold's points): only samples
   * farther than 15% of a's radius from all of them, keyed apart (x).
   */
  private samplesVsBody(a: Body, b: Body, margin: number, out: Contact[], guard?: Guard): void {
    const S = a.shape.samples, tag = guard ? "x" : "", tol = 0.15 * a.shape.radius;
    const far = b.shape.radius + margin;
    for (let s = 0; s < S.length; s += 4) {
      rotate(a.q, 0, S[s]!, S[s + 1]!, S[s + 2]!, _a);
      const wx = a.p[0]! + _a[0]!, wy = a.p[1]! + _a[1]!, wz = a.p[2]! + _a[2]!, r = S[s + 3]!;
      const ox = wx - b.p[0]!, oy = wy - b.p[1]!, oz = wz - b.p[2]!;
      // beyond b's bounding sphere: nothing to meet (the field is at least that far)
      if (ox * ox + oy * oy + oz * oz > (far + r) * (far + r)) continue;
      rotateInv(b.q, 0, ox, oy, oz, _b);
      const d = b.shape.sdf(_b[0]!, _b[1]!, _b[2]!, _g) - r;
      if (!(d < margin)) continue;
      rotate(b.q, 0, _g[0]!, _g[1]!, _g[2]!, _c);
      let nx = _c[0]!, ny = _c[1]!, nz = _c[2]!;
      if (guard && RigidWorld.near(guard, wx, wy, wz, tol)) continue;
      // a dynamic body against a static one is a world contact for a; keep the dynamic one as a
      const c = a.active ? this.make(a, b, `${a.id}|${b.id}|${tag}${s}`, Math.sqrt(a.friction * b.friction))
        : this.make(b, a, `${b.id}|${a.id}|r${tag}${s}`, Math.sqrt(a.friction * b.friction));
      if (!c) continue;
      const pax = wx - nx * r, pay = wy - ny * r, paz = wz - nz * r;
      const pbx = pax - nx * d, pby = pay - ny * d, pbz = paz - nz * d;
      if (a.active) this.anchor(c, nx, ny, nz, pax, pay, paz, pbx, pby, pbz, r, 0);
      else { nx = -nx; ny = -ny; nz = -nz; this.anchor(c, nx, ny, nz, pbx, pby, pbz, pax, pay, paz, 0, r); }
      out.push(c);
    }
  }

  /** A contact for key: the last step's warm-started (multiplier and penalty decayed), or a fresh one. */
  private make(a: Body, b: Body | null, key: string, friction: number): Contact | null {
    const mEff = b && b.active ? (a.mass * b.mass) / (a.mass + b.mass) : a.mass;
    const old = this.prev.get(key);
    const c = new Contact(a, b, key);
    c.friction = friction; c.mEff = mEff;
    if (old) {
      for (let i = 0; i < 3; i++) {
        c.lambda[i] = old.lambda[i]! * this.alpha * this.gamma;
        c.k[i] = Math.min(K_MAX * mEff, Math.max(K_MIN * mEff, old.k[i]! * this.gamma));
      }
      if (old.stick) { c.stick = true; c.ra.set(old.ra); c.rb.set(old.rb); }
    } else c.k.fill(Math.max(K_MIN, this.kStart / this.h2) * mEff);
    return c;
  }

  /** Normal, tangents, anchors (unless kept from a sticking contact) and the rows' starting values. */
  private anchor(c: Contact, nx: number, ny: number, nz: number, pax: number, pay: number, paz: number, pbx: number, pby: number, pbz: number, da: number, db: number): void {
    c.n[0] = nx; c.n[1] = ny; c.n[2] = nz;
    // tangents: any basis orthogonal to n (Frisvad / Duff et al. 2017)
    const sg = nz >= 0 ? 1 : -1, aa = -1 / (sg + nz), bb = nx * ny * aa;
    c.t1[0] = 1 + sg * nx * nx * aa; c.t1[1] = sg * bb; c.t1[2] = -sg * nx;
    c.t2[0] = bb; c.t2[1] = sg + ny * ny * aa; c.t2[2] = -ny;
    const a = c.a, b = c.b;
    // a kept anchor must still be where the contact is: a rolling body sticks too, but its contact
    // moves over it (keeping the material point would pin it and drag the ball into the ground)
    if (c.stick) {
      this.points(c, _a, _b);
      const tol = 0.5 * this.margin;
      if (Math.hypot(_a[0]! - pax, _a[1]! - pay, _a[2]! - paz) > tol || Math.hypot(_b[0]! - pbx, _b[1]! - pby, _b[2]! - pbz) > tol) c.stick = false;
    }
    if (!c.stick) {
      rotateInv(a.q, 0, pax - a.p[0]!, pay - a.p[1]!, paz - a.p[2]!, c.ra);
      if (b) rotateInv(b.q, 0, pbx - b.p[0]!, pby - b.p[1]!, pbz - b.p[2]!, c.rb);
      else { c.rb[0] = pbx; c.rb[1] = pby; c.rb[2] = pbz; }
    }
    // the normal row's core anchors, always fresh
    c.rad = da + db;
    rotateInv(a.q, 0, pax + nx * da - a.p[0]!, pay + ny * da - a.p[1]!, paz + nz * da - a.p[2]!, c.ka);
    if (b) rotateInv(b.q, 0, pbx - nx * db - b.p[0]!, pby - ny * db - b.p[1]!, pbz - nz * db - b.p[2]!, c.kb);
    else { c.kb[0] = pbx - nx * db; c.kb[1] = pby - ny * db; c.kb[2] = pbz - nz * db; }
    // the rows at the start of the step, from the anchors (a kept anchor carries its slip)
    this.cores(c, _a, _b);
    c.C0[0] = (_a[0]! - _b[0]!) * nx + (_a[1]! - _b[1]!) * ny + (_a[2]! - _b[2]!) * nz - c.rad;
    this.points(c, _a, _b);
    const dx = _a[0]! - _b[0]!, dy = _a[1]! - _b[1]!, dz = _a[2]! - _b[2]!;
    c.C0[1] = dx * c.t1[0]! + dy * c.t1[1]! + dz * c.t1[2]!;
    c.C0[2] = dx * c.t2[0]! + dy * c.t2[1]! + dz * c.t2[2]!;
  }

  /** World core anchors (the normal row's) at the bodies' current poses. */
  private cores(c: Contact, pa: Float64Array, pb: Float64Array): void {
    const a = c.a, b = c.b;
    rotate(a.q, 0, c.ka[0]!, c.ka[1]!, c.ka[2]!, pa);
    pa[0] = pa[0]! + a.p[0]!; pa[1] = pa[1]! + a.p[1]!; pa[2] = pa[2]! + a.p[2]!;
    if (b) {
      rotate(b.q, 0, c.kb[0]!, c.kb[1]!, c.kb[2]!, pb);
      pb[0] = pb[0]! + b.p[0]!; pb[1] = pb[1]! + b.p[1]!; pb[2] = pb[2]! + b.p[2]!;
    } else pb.set(c.kb);
  }

  /** World anchor points of a contact at the bodies' current poses. */
  private points(c: Contact, pa: Float64Array, pb: Float64Array): void {
    const a = c.a, b = c.b;
    rotate(a.q, 0, c.ra[0]!, c.ra[1]!, c.ra[2]!, pa);
    pa[0] = pa[0]! + a.p[0]!; pa[1] = pa[1]! + a.p[1]!; pa[2] = pa[2]! + a.p[2]!;
    if (b) {
      rotate(b.q, 0, c.rb[0]!, c.rb[1]!, c.rb[2]!, pb);
      pb[0] = pb[0]! + b.p[0]!; pb[1] = pb[1]! + b.p[1]!; pb[2] = pb[2]! + b.p[2]!;
    } else pb.set(c.rb);
  }

  // --- colouring -------------------------------------------------------------------------------

  /** Greedy colouring of dynamic bodies over shared contacts, in id order (deterministic). */
  private colour(): void {
    let max = 0;
    const used = new Set<number>();
    const bodies = this.bodies.filter((b) => b.active).sort((x, y) => x.id - y.id);
    for (const b of bodies) b.colour = -1;
    for (const b of bodies) {
      used.clear();
      for (const c of b.contacts) {
        const o = c.a === b ? c.b : c.a;
        if (o && o.active && o.colour >= 0) used.add(o.colour);
      }
      let k = 0;
      while (used.has(k)) k++;
      b.colour = k; max = Math.max(max, k + 1);
    }
    this.colours = max;
  }

  // --- the solve -------------------------------------------------------------------------------

  /** Rows' current values (stabilised normal), into c.C. */
  private evaluate(c: Contact): void {
    const n = c.n, t1 = c.t1, t2 = c.t2;
    this.cores(c, _a, _b);
    const Cn = (_a[0]! - _b[0]!) * n[0]! + (_a[1]! - _b[1]!) * n[1]! + (_a[2]! - _b[2]!) * n[2]! - c.rad;
    this.points(c, _a, _b);
    const dx = _a[0]! - _b[0]!, dy = _a[1]! - _b[1]!, dz = _a[2]! - _b[2]!;
    // a gap is kept whole; of a penetration present at the start, only (1 - alpha) is corrected per step
    const c0 = c.C0[0]!;
    c.C[0] = c0 < 0 ? Cn - this.alpha * c0 : Cn;
    c.C[1] = dx * t1[0]! + dy * t1[1]! + dz * t1[2]!;
    c.C[2] = dx * t2[0]! + dy * t2[1]! + dz * t2[2]!;
  }

  /** evaluate(c), with the primal body's lever arms already in _k (core) and _s (surface): `own`, it is c.a. */
  private evaluateFrom(c: Contact, own: boolean): void {
    const n = c.n, t1 = c.t1, t2 = c.t2, me = own ? c.a : c.b!, o = own ? c.b : c.a;
    // core points: the primal body's from _k, the other's rotated (or a static's, as it is)
    const pa = own ? _p : _o, pb = own ? _o : _p;
    _p[0] = _k[0]! + me.p[0]!; _p[1] = _k[1]! + me.p[1]!; _p[2] = _k[2]! + me.p[2]!;
    if (o) {
      const kx = own ? c.kb : c.ka;
      rotate(o.q, 0, kx[0]!, kx[1]!, kx[2]!, _o);
      _o[0] = _o[0]! + o.p[0]!; _o[1] = _o[1]! + o.p[1]!; _o[2] = _o[2]! + o.p[2]!;
    } else _o.set(c.kb);
    const Cn = (pa[0]! - pb[0]!) * n[0]! + (pa[1]! - pb[1]!) * n[1]! + (pa[2]! - pb[2]!) * n[2]! - c.rad;
    _p[0] = _s[0]! + me.p[0]!; _p[1] = _s[1]! + me.p[1]!; _p[2] = _s[2]! + me.p[2]!;
    if (o) {
      const rx = own ? c.rb : c.ra;
      rotate(o.q, 0, rx[0]!, rx[1]!, rx[2]!, _o);
      _o[0] = _o[0]! + o.p[0]!; _o[1] = _o[1]! + o.p[1]!; _o[2] = _o[2]! + o.p[2]!;
    } else _o.set(c.rb);
    const dx = pa[0]! - pb[0]!, dy = pa[1]! - pb[1]!, dz = pa[2]! - pb[2]!;
    const c0 = c.C0[0]!;
    c.C[0] = c0 < 0 ? Cn - this.alpha * c0 : Cn;
    c.C[1] = dx * t1[0]! + dy * t1[1]! + dz * t1[2]!;
    c.C[2] = dx * t2[0]! + dy * t2[1]! + dz * t2[2]!;
  }

  private primal(b: Body, h2: number): void {
    const A = _A, r = _rhs, m = b.mass / h2;
    A.fill(0);
    worldInertia(b.q, 0, b.inertia[0], b.inertia[1], b.inertia[2], _I);
    for (let i = 0; i < 3; i++) {
      A[i * 6 + i] = m;
      for (let j = 0; j < 3; j++) A[(3 + i) * 6 + 3 + j] = _I[i * 3 + j]! / h2;
    }
    rotationBetween(b.q, 0, b.qy, 0, _c);
    for (let i = 0; i < 3; i++) {
      r[i] = m * (b.p[i]! - b.py[i]!);
      r[3 + i] = (_I[i * 3]! * _c[0]! + _I[i * 3 + 1]! * _c[1]! + _I[i * 3 + 2]! * _c[2]!) / h2;
    }
    for (const c of b.contacts) {
      const own = c.a === b, sign = own ? 1 : -1;
      // lever arms from b's centre to its anchors: the core one (normal row) and the surface one (friction),
      // rotated once and used for both the rows' values (evaluate's, the same arithmetic) and the Jacobian
      if (own) { rotate(b.q, 0, c.ka[0]!, c.ka[1]!, c.ka[2]!, _k); rotate(b.q, 0, c.ra[0]!, c.ra[1]!, c.ra[2]!, _s); }
      else { rotate(b.q, 0, c.kb[0]!, c.kb[1]!, c.kb[2]!, _k); rotate(b.q, 0, c.rb[0]!, c.rb[1]!, c.rb[2]!, _s); }
      this.evaluateFrom(c, own);
      const kx = _k[0]!, ky = _k[1]!, kz = _k[2]!, karm = Math.hypot(kx, ky, kz);
      const sx = _s[0]!, sy = _s[1]!, sz = _s[2]!, sarm = Math.hypot(sx, sy, sz);
      // friction: the tangent pair clamped to the disc of radius mu |lambda_n| (Coulomb's cone, not a box)
      const fn = Math.abs(c.lambda[0]!) * c.friction;
      let f1 = c.k[1]! * c.C[1]! + c.lambda[1]!, f2 = c.k[2]! * c.C[2]! + c.lambda[2]!;
      const ft = Math.hypot(f1, f2);
      // a sliding pair's force is held at the disc, so its penalty stiffens the step only by the clamp's
      // scale (full k would brake a sliding body every iteration). The normal row keeps k even when apart:
      // the paper's proximal term, without which a body falls through the step it is about to hit
      let slide = 1;
      if (ft > fn) { slide = ft > 0 ? fn / ft : 0; f1 *= slide; f2 *= slide; }
      const fN = c.k[0]! * c.C[0]! + c.lambda[0]!;
      for (let row = 0; row < 3; row++) {
        const d = row === 0 ? c.n : row === 1 ? c.t1 : c.t2;
        const f = row === 0 ? Math.min(0, fN) : row === 1 ? f1 : f2;
        const ax = row === 0 ? kx : sx, ay = row === 0 ? ky : sy, az = row === 0 ? kz : sz, arm = row === 0 ? karm : sarm;
        _J[0] = sign * d[0]!; _J[1] = sign * d[1]!; _J[2] = sign * d[2]!;
        _J[3] = sign * (ay * d[2]! - az * d[1]!); _J[4] = sign * (az * d[0]! - ax * d[2]!); _J[5] = sign * (ax * d[1]! - ay * d[0]!);
        const k = row === 0 ? c.k[0]! : c.k[row]! * slide;
        // (solve6 reads the lower triangle only)
        for (let i = 0; i < 6; i++) {
          const kj = k * _J[i]!;
          r[i] = r[i]! + _J[i]! * f;
          for (let j = 0; j <= i; j++) A[i * 6 + j] = A[i * 6 + j]! + kj * _J[j]!;
        }
        // geometric stiffness (diagonal bound of the rotation's second derivative): keeps it positive definite
        const gs = Math.abs(f) * arm;
        A[21] = A[21]! + gs; A[28] = A[28]! + gs; A[35] = A[35]! + gs;
      }
    }
    solve6(A, r);
    b.p[0] = b.p[0]! - r[0]!; b.p[1] = b.p[1]! - r[1]!; b.p[2] = b.p[2]! - r[2]!;
    rotateBy(b.q, 0, -r[3]!, -r[4]!, -r[5]!);
  }

  private dual(c: Contact): void {
    this.evaluate(c);
    const kMax = K_MAX * c.mEff, beta = this.beta * c.mEff;
    const ln = Math.min(0, c.k[0]! * c.C[0]! + c.lambda[0]!);
    c.lambda[0] = ln;
    if (ln < 0) c.k[0] = Math.min(kMax, c.k[0]! + beta * Math.abs(c.C[0]!));
    const fn = Math.abs(ln) * c.friction;
    let l1 = c.k[1]! * c.C[1]! + c.lambda[1]!, l2 = c.k[2]! * c.C[2]! + c.lambda[2]!;
    const lt = Math.hypot(l1, l2);
    if (lt > fn) { const s = lt > 0 ? fn / lt : 0; l1 *= s; l2 *= s; }
    else {
      // sticking: the tangent penalties stiffen
      c.k[1] = Math.min(kMax, c.k[1]! + beta * Math.abs(c.C[1]!));
      c.k[2] = Math.min(kMax, c.k[2]! + beta * Math.abs(c.C[2]!));
    }
    c.lambda[1] = l1; c.lambda[2] = l2;
  }

  /** Kinetic energy, for tests and diagnostics. */
  energy(): number {
    let e = 0;
    for (const b of this.bodies) {
      if (!b.dynamic) continue;
      e += 0.5 * b.mass * (b.v[0]! ** 2 + b.v[1]! ** 2 + b.v[2]! ** 2);
      rotateInv(b.q, 0, b.w[0]!, b.w[1]!, b.w[2]!, _a);
      e += 0.5 * (b.inertia[0] * _a[0]! ** 2 + b.inertia[1] * _a[1]! ** 2 + b.inertia[2] * _a[2]! ** 2);
    }
    return e;
  }
}

/** How fast any point of an awake body may move (m/s): |v| + |w| x its radius (a spinning rock's corners outrun its centre). */
function sweepSpeed(b: Body): number {
  return b.active ? Math.hypot(b.v[0]!, b.v[1]!, b.v[2]!) + Math.hypot(b.w[0]!, b.w[1]!, b.w[2]!) * b.shape.radius : 0;
}

/** Body radii a step's sweep may reach (contacts are looked for over the motion, capped): a body moving further in a
 * step tunnels regardless, and an uncapped sweep at a blow-up's speeds asks for every triangle of a height field
 * under it, which pins the CPU for minutes. */
const SWEEP_RADII = 2;
/** How far (m) any point of a body may move in a step of h, as far as contacts are concerned. */
function sweepOf(b: Body, h: number): number {
  return Math.min(sweepSpeed(b) * h, SWEEP_RADII * b.shape.radius);
}

/** A shape's rounding: the radius its surface stands off its core (sphere, capsule), else 0. */
function rounding(s: Shape): number { return s.kind === "sphere" ? s.dims?.[0] ?? 0 : s.kind === "capsule" ? s.dims?.[1] ?? 0 : 0; }

/** Half-extent (m) of the box that stands for a plane in the collision module. */
const PLANE_EXTENT = 1e4;

/** A ground plane y = h as a static field (and, for analytic bodies' manifolds, a 20 km box under it). */
export function groundPlane(h = 0, friction = 0.6): StaticField {
  return {
    friction, shape: { kind: "box", half: [PLANE_EXTENT, PLANE_EXTENT, PLANE_EXTENT], position: [0, h - PLANE_EXTENT, 0] },
    sdf(_x, y, _z, g) { g[0] = 0; g[1] = 1; g[2] = 0; return y - h; },
  };
}

/** The plane through point p with unit normal n (a 20 km box behind it for the manifolds). */
export function staticPlane(n: readonly [number, number, number], p: readonly [number, number, number] = [0, 0, 0], friction = 0.6): StaticField {
  const [nx, ny, nz] = n, L = PLANE_EXTENT;
  // the rotation taking +y to n (shortest arc)
  const w = 1 + ny, l = Math.hypot(nz, 0, -nx, w);
  const rotation: [number, number, number, number] = w < 1e-9 ? [1, 0, 0, 0] : [nz / l, 0, -nx / l, w / l];
  return {
    friction, shape: { kind: "box", half: [L, L, L], position: [p[0] - nx * L, p[1] - ny * L, p[2] - nz * L], rotation },
    sdf(x, y, z, g) { g[0] = nx; g[1] = ny; g[2] = nz; return (x - p[0]) * nx + (y - p[1]) * ny + (z - p[2]) * nz; },
  };
}

/** A static box (half-extents, centre, rotation x y z w). */
export function staticBox(half: readonly [number, number, number], position: readonly [number, number, number], rotation: readonly [number, number, number, number] = [0, 0, 0, 1], friction = 0.6): StaticField {
  const q = Float64Array.from(rotation), t = new Float64Array(3), g0 = new Float64Array(3);
  return {
    friction, shape: { kind: "box", half, position, rotation },
    sdf(x, y, z, g) {
      rotateInv(q, 0, x - position[0], y - position[1], z - position[2], t);
      const qx = Math.abs(t[0]!) - half[0], qy = Math.abs(t[1]!) - half[1], qz = Math.abs(t[2]!) - half[2];
      const ox = Math.max(qx, 0), oy = Math.max(qy, 0), oz = Math.max(qz, 0), o = Math.hypot(ox, oy, oz);
      let d: number;
      if (o > 0) { g0[0] = (Math.sign(t[0]!) * ox) / o; g0[1] = (Math.sign(t[1]!) * oy) / o; g0[2] = (Math.sign(t[2]!) * oz) / o; d = o; }
      else {
        g0.fill(0);
        if (qx >= qy && qx >= qz) { g0[0] = t[0]! < 0 ? -1 : 1; d = qx; } else if (qy >= qz) { g0[1] = t[1]! < 0 ? -1 : 1; d = qy; } else { g0[2] = t[2]! < 0 ? -1 : 1; d = qz; }
      }
      rotate(q, 0, g0[0]!, g0[1]!, g0[2]!, g);
      return d;
    },
  };
}

/**
 * A height field: nx x nz heights (row-major by z, spacing dx, dz) from `origin`, the collision
 * module's triangulation (cell (i, j) split along (i, j)-(i+1, j+1)); NaN cells are holes. Its sdf
 * (for field bodies) is the distance to the triangle's plane below or above the point; Infinity
 * off the grid or over a hole.
 */
export function staticHeightfield(nx: number, nz: number, dx: number, dz: number, heights: ArrayLike<number>, origin: readonly [number, number, number] = [0, 0, 0], friction = 0.6): StaticField {
  const H = Float32Array.from(heights as ArrayLike<number>); // the module keeps f32 heights: the same surface
  return {
    friction, shape: { kind: "heightfield", nx, nz, dx, dz, heights: H, origin },
    sdf(x, y, z, g) {
      const fx = (x - origin[0]) / dx, fz = (z - origin[2]) / dz;
      if (!(fx >= 0 && fz >= 0 && fx <= nx - 1 && fz <= nz - 1)) return Infinity;
      const i = Math.min(Math.floor(fx), nx - 2), j = Math.min(Math.floor(fz), nz - 2), u = fx - i, w = fz - j;
      const h00 = H[j * nx + i]!, h10 = H[j * nx + i + 1]!, h01 = H[(j + 1) * nx + i]!, h11 = H[(j + 1) * nx + i + 1]!;
      // slopes dh/dx, dh/dz of the triangle the point is over
      const sx = (w >= u ? h11 - h01 : h10 - h00) / dx, sz = (w >= u ? h01 - h00 : h11 - h10) / dz;
      const hy = origin[1] + h00 + sx * u * dx + sz * w * dz;
      if (!Number.isFinite(hy)) return Infinity;
      const l = Math.hypot(sx, 1, sz);
      g[0] = -sx / l; g[1] = 1 / l; g[2] = -sz / l;
      return (y - hy) / l;
    },
  };
}
