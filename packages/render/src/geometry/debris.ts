// Debris as rigid bodies: the pieces a blast throws (shatter.ts: glass shards, splintered sash lengths) put
// into @stonelab/physics's RigidWorld (AVBD contact with friction, collide's broad phase) against the static
// set they fly through -- reveals, sills, the plinth, the pavement and kerb, the road -- and pushed by the gas
// they fly through: drag on each body is taken against the gas's own velocity and density (the fire sim's,
// sampled by the host), on the area the body shows the flow. So a shard that leaves inside the fireball rides
// it out and slows where it slows, a shard that clips a jamb bounces off it, and the pieces pile up on the
// pavement instead of tipping flat by rule.
//
// Chips (Piece.flake) are glitter: too small to matter to anything they hit, so not bodies in the world but
// flakes flown alongside it -- drag on the face they show the flow as they tumble, gravity -- that land flat
// on the ground or whatever low static they come down on (pavement, kerb, plinth), where they catch the light.
//
// Pre-cut pieces (masonry.ts: chunks of brickwork, stones) break where they hit: an impact that changes a piece's
// velocity by more than its `split` lets go its children in its place and motion, a level deeper for every
// doubling past it (a chunk landing hard comes apart further than one that bumps a sill), pushed apart a little.
// Every hard impact of a dusty piece is kept (impacts) for the host to raise dust from.
//
// Stepped forward only (a film, frame by frame): advance(t) runs the world to t at a fixed step and keeps the
// last two states, pose(i, t) interpolates between them. Deterministic for the same pieces, statics and gas.
import { RigidWorld, box as boxShape, hullProps, shapeFromHull, staticBox, groundPlane, type Body, type Shape } from "@stonelab/physics/rigid";
import { MeshBuilder, type Mesh, type Vec3, cross, sub } from "./mesh.js";
import { box, prism } from "./primitives.js";
import type { Piece } from "./shatter.js";
import { M_RUBBLE_FACE, M_RUBBLE_INNER, M_RUBBLE_JOINT, M_RUBBLE_SECTION, M_RUBBLE_STONE, restMask } from "./masonry.js";

/** An axis-aligned static box (lo, hi corners) in the debris frame. */
export interface StaticBox { lo: Vec3; hi: Vec3 }

/** The gas at time t and point (x, y, z) in the debris frame: writes its velocity (m/s) to out[0..2] and its
 * density (kg/m^3) to out[3]. Still air: 0, 0, 0, 1.2. */
export type Gas = (t: number, x: number, y: number, z: number, out: Float64Array) => void;

export const STILL_AIR: Gas = (_t, _x, _y, _z, o) => { o[0] = 0; o[1] = 0; o[2] = 0; o[3] = 1.2; };

export interface DebrisOptions {
  /** Step (s); default 1/480 -- a 4 mm shard at 20 m/s moves 4 cm a step, inside collide's speculative reach. */
  dt?: number;
  /** Hull pairs' contacts (RigidWorld.hullContacts; default "manifold": the plates need no samples). */
  hullContacts?: "manifold+samples" | "manifold" | "samples";
  /** Solver iterations per step (default 6). */
  iterations?: number;
  /** Ground height (m) under everything (the road); default 0. */
  ground?: number;
  /** Densities (kg/m^3) by piece material; default: 2500 (glass) for thin pieces, 550 (painted pine) otherwise. */
  density?: (p: Piece) => number;
}

/** A posed piece: centre and local axes (u, v, n) in the debris frame, its velocity and spin. */
export interface PiecePose { pos: Vec3; axes: [Vec3, Vec3, Vec3]; vel: Vec3; spin: Vec3 }

/** A hard knock: when (s), where (debris frame), the change in velocity it made (m/s), the piece's mass (kg). */
export interface Impact { t: number; at: Vec3; dv: number; mass: number; piece: number }

/** A dusty piece's knock below this (m/s) raises nothing worth drawing. */
const IMPACT_DV = 1.5;
const GRAVITY = 9.81;

const CD_PLATE = 1.17, CD_BOX = 1.05;
/** Spin's own decay (1/s): the air's torque on a tumbling piece, lumped. */
const SPIN_DECAY = 0.4;
/** A flake's tumble dies faster: the air's torque against its inertia goes as 1/size^2. */
const FLAKE_SPIN_DECAY = 1.5;
const STATE = 13; // p(3) q(4) v(3) w(3)

// 3x3 rotations, row-major; quaternions x y z w
type M3 = number[];
const mulM = (a: M3, b: M3): M3 => {
  const o = new Array(9).fill(0);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) for (let k = 0; k < 3; k++) o[i * 3 + j] += a[i * 3 + k]! * b[k * 3 + j]!;
  return o;
};
const trM = (a: M3): M3 => [a[0]!, a[3]!, a[6]!, a[1]!, a[4]!, a[7]!, a[2]!, a[5]!, a[8]!];
const mulMv = (a: M3, v: ArrayLike<number>): Vec3 => [a[0]! * v[0]! + a[1]! * v[1]! + a[2]! * v[2]!, a[3]! * v[0]! + a[4]! * v[1]! + a[5]! * v[2]!, a[6]! * v[0]! + a[7]! * v[1]! + a[8]! * v[2]!];
function quatFromM(m: M3): [number, number, number, number] {
  const [a, b, c, d, e, f, g, h, i] = m as [number, number, number, number, number, number, number, number, number];
  const tr = a + e + i;
  let x: number, y: number, z: number, w: number;
  if (tr > 0) { const s = Math.sqrt(tr + 1) * 2; w = s / 4; x = (h - f) / s; y = (c - g) / s; z = (d - b) / s; }
  else if (a > e && a > i) { const s = Math.sqrt(1 + a - e - i) * 2; w = (h - f) / s; x = s / 4; y = (b + d) / s; z = (c + g) / s; }
  else if (e > i) { const s = Math.sqrt(1 + e - a - i) * 2; w = (c - g) / s; x = (b + d) / s; y = s / 4; z = (f + h) / s; }
  else { const s = Math.sqrt(1 + i - a - e) * 2; w = (d - b) / s; x = (c + g) / s; y = (f + h) / s; z = s / 4; }
  const l = Math.hypot(x, y, z, w);
  return [x / l, y / l, z / l, w / l];
}
function mFromQuat(x: number, y: number, z: number, w: number): M3 {
  return [
    1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
    2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
    2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
  ];
}
/** The piece's local axes as columns. */
const axesM = (a: [Vec3, Vec3, Vec3]): M3 => [a[0][0], a[1][0], a[2][0], a[0][1], a[1][1], a[2][1], a[0][2], a[1][2], a[2][2]];

/** How each piece is a body: its shape, and where the body frame sits in the piece's local frame
 * (local = R b + com), and what it shows the flow (faces: local normal and area). */
interface Rig { shape: Shape | null; R: M3; com: Vec3; faces: { n: Vec3; area: number }[]; cd: number; density: number }

function rig(p: Piece, density: number): Rig {
  if (p.flake) {
    let area = 0;
    for (let i = 0; i < p.outline!.length; i++) { const a = p.outline![i]!, b = p.outline![(i + 1) % p.outline!.length]!; area += (a[0] * b[1] - b[0] * a[1]) / 2; }
    return { shape: null, R: [1, 0, 0, 0, 1, 0, 0, 0, 1], com: [0, 0, 0], faces: [{ n: [0, 0, 1], area: Math.abs(area) }], cd: CD_PLATE, density };
  }
  if (p.outline) {
    const t = p.thickness / 2, pts: number[] = [];
    for (const [x, y] of p.outline) pts.push(x, y, -t, x, y, t);
    const P = hullProps(pts, { samples: 32, maxVertices: 32 });
    let area = 0, perim = 0;
    for (let i = 0; i < p.outline.length; i++) {
      const a = p.outline[i]!, b = p.outline[(i + 1) % p.outline.length]!;
      area += (a[0] * b[1] - b[0] * a[1]) / 2;
      perim += Math.hypot(b[0] - a[0], b[1] - a[1]);
    }
    // the plate's face, and its rim as a lumped edge (seen edge-on, a quarter of it faces the flow on average)
    return { shape: shapeFromHull(P), R: Array.from(P.R), com: [...P.com], faces: [{ n: [0, 0, 1], area: Math.abs(area) }, { n: [1, 0, 0], area: perim * p.thickness * 0.25 }, { n: [0, 1, 0], area: perim * p.thickness * 0.25 }], cd: CD_PLATE, density };
  }
  const h = p.half!;
  return { shape: boxShape(h[0], h[1], h[2]), R: [1, 0, 0, 0, 1, 0, 0, 0, 1], com: [0, 0, 0], faces: [{ n: [1, 0, 0], area: 4 * h[1] * h[2] }, { n: [0, 1, 0], area: 4 * h[0] * h[2] }, { n: [0, 0, 1], area: 4 * h[0] * h[1] }], cd: CD_BOX, density };
}

export class DebrisSim {
  readonly world: RigidWorld;
  readonly dt: number;
  /** Time of the current state, and of the one before it. */
  t = 0;
  private tPrev = 0;
  private readonly rigs: Rig[];
  private readonly order: number[];
  private nextRelease = 0;
  private readonly bodies: (Body | null)[];
  private cur: Float64Array;
  private prev: Float64Array;
  private readonly g = new Float64Array(4);
  /** Flakes in flight and landed: piece index -> state (p, q, v, w; landed). */
  private readonly flakes = new Map<number, { p: number[]; q: number[]; v: number[]; w: number[]; m: number; landed: boolean }>();
  /** The statics a flake can land on (tops under 1.5 m), and the ground. */
  private readonly floors: StaticBox[];
  private readonly ground: number;
  /** When each piece is let go (its own release, or the moment its parent broke) and when it broke (Infinity). */
  private readonly rel: Float64Array;
  private readonly ends: Float64Array;
  /** A broken piece's last state (it is drawn up to the step it broke in). */
  private readonly last = new Map<number, Float64Array>();
  /** Velocities at the start of the step (NaN: not a body then). */
  private vBefore: Float64Array;
  /** Hard knocks since the host last took them. */
  impacts: Impact[] = [];

  constructor(readonly pieces: Piece[], statics: StaticBox[], o: DebrisOptions = {}) {
    this.dt = o.dt ?? 1 / 480;
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (const p of pieces) for (let a = 0; a < 3; a++) { lo[a] = Math.min(lo[a]!, p.pos[a]!); hi[a] = Math.max(hi[a]!, p.pos[a]!); }
    const origin: [number, number, number] = pieces.length ? [(lo[0]! + hi[0]!) / 2, 0, (lo[2]! + hi[2]!) / 2] : [0, 0, 0];
    this.world = new RigidWorld({ iterations: o.iterations ?? 6, origin, margin: 0.004, sleepSpeed: 0.08, sleepAfter: 0.3 });
    // the hulls here are thin plates (glass): collide's manifold holds a plate on a face or an edge, and the
    // off-normal samples (for a rock tipping over a ridge) would be most of the contacts, and of the cost
    this.world.hullContacts = o.hullContacts ?? "manifold";
    this.world.statics.push(groundPlane(o.ground ?? 0, 0.7));
    this.ground = o.ground ?? 0;
    this.floors = statics.filter((b) => b.hi[1] < 1.5);
    for (const s of statics) {
      const half: [number, number, number] = [(s.hi[0] - s.lo[0]) / 2, (s.hi[1] - s.lo[1]) / 2, (s.hi[2] - s.lo[2]) / 2];
      if (half.some((x) => !(x > 0))) continue;
      this.world.statics.push(staticBox(half, [(s.lo[0] + s.hi[0]) / 2, (s.lo[1] + s.hi[1]) / 2, (s.lo[2] + s.hi[2]) / 2], [0, 0, 0, 1], 0.6));
    }
    const dens = o.density ?? ((p: Piece) => p.density ?? (p.outline && p.thickness < 0.01 ? 2500 : 550));
    this.rigs = pieces.map((p) => rig(p, dens(p)));
    // (pieces waiting on a parent to break are let go by breakUp, not in this order)
    this.order = pieces.map((_, i) => i).filter((i) => Number.isFinite(pieces[i]!.release)).sort((a, b) => pieces[a]!.release - pieces[b]!.release);
    this.rel = new Float64Array(pieces.map((p) => p.release));
    this.ends = new Float64Array(pieces.length).fill(Infinity);
    this.vBefore = new Float64Array(pieces.length * 3).fill(NaN);
    this.bodies = pieces.map(() => null);
    this.cur = new Float64Array(pieces.length * STATE);
    this.prev = new Float64Array(pieces.length * STATE);
  }

  /** Bodies released so far. */
  get released(): number { return this.nextRelease; }

  private release(upTo: number): void {
    while (this.nextRelease < this.order.length && this.pieces[this.order[this.nextRelease]!]!.release <= upTo) {
      const i = this.order[this.nextRelease++]!, p = this.pieces[i]!;
      this.let(i, p.pos, p.axes, p.vel, p.spin);
    }
  }

  /** Piece i into the world, its centre at `pos` with local axes `axes`, moving with `vel` and `spin` there. */
  private let(i: number, pos: Vec3, axes: [Vec3, Vec3, Vec3], vel: Vec3, spin: Vec3): void {
    const p = this.pieces[i]!, r = this.rigs[i]!;
    const A = axesM(axes), Q = mulM(A, r.R), c = mulMv(A, r.com);
    if (!r.shape) {
      this.flakes.set(i, { p: [...pos], q: quatFromM(Q), v: [...vel], w: [...spin], m: r.density * r.faces[0]!.area * p.thickness, landed: false });
      return;
    }
    this.bodies[i] = this.world.add({
      shape: r.shape, density: r.density, friction: p.rest ? 0.6 : 0.45,
      position: [pos[0] + c[0], pos[1] + c[1], pos[2] + c[2]], rotation: quatFromM(Q),
      // the piece's motion is about its centre: at the centre of mass it is v + w x c
      velocity: [...cross(spin, c).map((x, k) => x + vel[k]!)] as [number, number, number], spin: [...spin],
    });
  }

  /** A piece's frame now (centre, axes; its body's pose turned back to the piece's own frame). */
  private frameOf(i: number): { pos: Vec3; A: M3 } {
    const b = this.bodies[i]!, r = this.rigs[i]!;
    const A = mulM(mFromQuat(b.q[0]!, b.q[1]!, b.q[2]!, b.q[3]!), trM(r.R)), ac = mulMv(A, r.com);
    return { pos: [b.p[0]! - ac[0], b.p[1]! - ac[1], b.p[2]! - ac[2]], A };
  }

  /** Break piece i (an impact of dv m/s at time t): its children a level down for every doubling of dv past
   * its threshold, each where it sat in it and moving with it, pushed apart by a share of the knock. */
  private breakUp(i: number, dv: number, t: number): void {
    const p = this.pieces[i]!, b = this.bodies[i]!;
    const levels = 1 + Math.floor(1.5 * Math.log2(dv / p.split!));
    let kids = [i];
    for (let l = 0; l < levels; l++) {
      const next = kids.flatMap((k) => this.pieces[k]!.children ?? [k]);
      if (next.length === kids.length) break;
      kids = next;
    }
    const { pos, A } = this.frameOf(i);
    const Ar = axesM(p.axes), ArT = trM(Ar);
    const com: Vec3 = [b.p[0]!, b.p[1]!, b.p[2]!], v: Vec3 = [b.v[0]!, b.v[1]!, b.v[2]!], w: Vec3 = [b.w[0]!, b.w[1]!, b.w[2]!];
    // (a hash of the piece and the time: deterministic, no shared stream to disturb)
    let h = (i * 2654435761 + Math.round(t * 1e4) * 40503) >>> 0;
    const rnd = () => { h = (Math.imul(h ^ (h >>> 15), 0x2c1b3c6d) + 0x9e3779b9) >>> 0; return (h >>> 8) / 16777216 - 0.5; };
    const state = new Float64Array(STATE);
    state.set(b.p, 0); state.set(b.q, 3); state.set(b.v, 7); state.set(b.w, 10);
    this.last.set(i, state);
    this.ends[i] = t;
    this.world.remove(b);
    this.bodies[i] = null;
    for (const k of kids) {
      const c = this.pieces[k]!;
      // its place in the parent's own frame at rest, carried to the parent's pose now
      const off = mulMv(ArT, sub(c.pos, p.pos));
      const at = add3(pos, mulMv(A, off));
      const Ak = mulM(A, mulM(ArT, axesM(c.axes)));
      const r = sub(at, com), dir = normalize3(r), push = dv * (0.1 + 0.1 * (rnd() + 0.5));
      const vel = add3(add3(v, cross(w, r)), [dir[0] * push + rnd() * 0.1 * dv, dir[1] * push + Math.abs(rnd()) * 0.08 * dv, dir[2] * push + rnd() * 0.1 * dv]);
      const spin: Vec3 = [w[0] + rnd() * 0.6 * dv, w[1] + rnd() * 0.6 * dv, w[2] + rnd() * 0.6 * dv];
      this.rel[k] = t;
      this.let(k, at, [[Ak[0]!, Ak[3]!, Ak[6]!], [Ak[1]!, Ak[4]!, Ak[7]!], [Ak[2]!, Ak[5]!, Ak[8]!]], vel, spin);
    }
  }

  /** After a step: each dusty body's knock (its change in velocity beyond gravity's); a hard one against the
   * ground or a static (the road, a sill, the wall) is kept and breaks a pre-cut piece. Knocks between pieces in
   * the air -- neighbours jostling as a panel opens -- break one only if three times as hard: a chunk mostly
   * holds together in flight and comes apart where it lands. */
  private knocks(t: number): void {
    const vb = this.vBefore;
    for (let i = 0; i < this.bodies.length; i++) {
      const b = this.bodies[i], p = this.pieces[i]!;
      if (!b || !p.dusty || b.asleep || Number.isNaN(vb[3 * i]!)) continue;
      const dv = Math.hypot(b.v[0]! - vb[3 * i]!, b.v[1]! - vb[3 * i + 1]! + GRAVITY * this.dt, b.v[2]! - vb[3 * i + 2]!);
      if (dv < IMPACT_DV) continue;
      const landed = b.contacts.some((c) => c.b === null);
      if (!landed && dv < 3 * IMPACT_DV) continue;
      this.impacts.push({ t, at: [b.p[0]!, b.p[1]!, b.p[2]!], dv, mass: b.mass, piece: i });
      if (p.children && p.split !== undefined && dv > (landed ? 1 : 3) * p.split) this.breakUp(i, dv, t);
    }
  }

  /** Take the impacts since the last call. */
  takeImpacts(): Impact[] { const out = this.impacts; this.impacts = []; return out; }

  /** The gas's push on every awake body: drag against the flow on the area each shows it. */
  private drag(gas: Gas, t: number): void {
    const g = this.g;
    for (let i = 0; i < this.bodies.length; i++) {
      const b = this.bodies[i];
      if (!b || b.asleep) continue;
      gas(t, b.p[0]!, b.p[1]!, b.p[2]!, g);
      const rx = g[0]! - b.v[0]!, ry = g[1]! - b.v[1]!, rz = g[2]! - b.v[2]!, sp = Math.hypot(rx, ry, rz);
      if (sp < 1e-4) continue;
      const r = this.rigs[i]!, M = mulM(mFromQuat(b.q[0]!, b.q[1]!, b.q[2]!, b.q[3]!), trM(r.R));
      let A = 0;
      for (const f of r.faces) {
        const n = mulMv(M, f.n);
        A += f.area * Math.abs((n[0] * rx + n[1] * ry + n[2] * rz) / sp);
      }
      // F = 1/2 rho Cd A |v_rel| v_rel, capped so one step can't overshoot the gas's own speed
      const k = Math.min(0.5 * g[3]! * r.cd * A * sp, (0.8 * b.mass) / this.dt);
      b.force[0]! += k * rx; b.force[1]! += k * ry; b.force[2]! += k * rz;
    }
  }

  /** Where a flake at (x, z) would come to rest: the ground or the top of a low static under it. */
  private floorAt(x: number, y: number, z: number): number {
    let f = this.ground;
    for (const b of this.floors) if (x >= b.lo[0] && x <= b.hi[0] && z >= b.lo[2] && z <= b.hi[2] && b.hi[1] <= y + 0.05) f = Math.max(f, b.hi[1]);
    return f;
  }

  /** The flakes one step on: drag on the face each shows the flow (a flat chip side-on shows little), gravity,
   * the tumble; down on a floor, it lies flat where it lands. */
  private flyFlakes(gas: Gas, t: number): void {
    const g = this.g, dt = this.dt, decay = Math.exp(-FLAKE_SPIN_DECAY * dt);
    for (const [i, f] of this.flakes) {
      if (f.landed) continue;
      gas(t, f.p[0]!, f.p[1]!, f.p[2]!, g);
      const rx = g[0]! - f.v[0]!, ry = g[1]! - f.v[1]!, rz = g[2]! - f.v[2]!, sp = Math.hypot(rx, ry, rz);
      const [qx, qy, qz, qw] = f.q as [number, number, number, number];
      // the face's normal: the rotation's third column
      const nx = 2 * (qx * qz + qy * qw), ny = 2 * (qy * qz - qx * qw), nz = 1 - 2 * (qx * qx + qy * qy);
      const r = this.rigs[i]!;
      const A = r.faces[0]!.area * (0.15 + 0.85 * (sp > 1e-6 ? Math.abs(nx * rx + ny * ry + nz * rz) / sp : 0));
      const k = Math.min((0.5 * g[3]! * r.cd * A * sp) / f.m, 0.8 / dt);
      f.v[0]! += k * rx * dt; f.v[1]! += (k * ry - 9.81) * dt; f.v[2]! += k * rz * dt;
      const y0 = f.p[1]!;
      for (let a = 0; a < 3; a++) f.p[a]! += f.v[a]! * dt;
      // (back into the face it came out of: off it again, slower)
      if (f.p[2]! < 0.005 && f.v[2]! < 0 && y0 > 0.5) { f.p[2] = 0.005; f.v[2] = -0.3 * f.v[2]!; }
      // the tumble: rotate by w dt (world frame), then the air slows it
      const wl = Math.hypot(f.w[0]!, f.w[1]!, f.w[2]!), ang = wl * dt;
      if (ang > 1e-9) {
        const sh = Math.sin(ang / 2) / wl, dx = f.w[0]! * sh, dy = f.w[1]! * sh, dz = f.w[2]! * sh, dw = Math.cos(ang / 2);
        const x = dw * qx + dx * qw + dy * qz - dz * qy, y = dw * qy - dx * qz + dy * qw + dz * qx, z = dw * qz + dx * qy - dy * qx + dz * qw, w = dw * qw - dx * qx - dy * qy - dz * qz;
        const l = Math.hypot(x, y, z, w);
        f.q = [x / l, y / l, z / l, w / l];
      }
      for (let a = 0; a < 3; a++) f.w[a]! *= decay;
      const fl = this.floorAt(f.p[0]!, y0, f.p[2]!);
      if (f.p[1]! < fl + 0.001) {
        // landed: flat on the floor, face up or down as it came, turned about the vertical as it was
        f.p[1] = fl + 0.001;
        const up = ny >= 0 ? 1 : -1, yaw = Math.atan2(2 * (qw * qy + qx * qz), 1 - 2 * (qy * qy + qz * qz));
        // (rotate local z onto world +-y, then about y by its yaw)
        // ...not quite flat: a chip rests on the road's grit and on other glass, a few degrees off (so they
        // catch the light one by one, not all at once)
        const h = Math.sin(i * 12.9898 + 78.233) * 43758.5453, r1 = h - Math.floor(h), r2 = (h * 7.13) - Math.floor(h * 7.13);
        const off = (up > 0 ? -1 : 1) * Math.PI / 2 + (r1 - 0.5) * 0.35;
        const tilt = [Math.sin(off / 2), 0, 0, Math.cos(off / 2)];
        const roll = (r2 - 0.5) * 0.35, rl = [0, 0, Math.sin(roll / 2), Math.cos(roll / 2)];
        { const [ax, ay, az, aw] = tilt as [number, number, number, number], [bx, by, bz, bw] = rl as [number, number, number, number];
          tilt.splice(0, 4, aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz); }
        const yh = [0, Math.sin(yaw / 2), 0, Math.cos(yaw / 2)];
        const [ax, ay, az, aw] = yh as [number, number, number, number], [bx, by, bz, bw] = tilt as [number, number, number, number];
        f.q = [aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz];
        f.v = [0, 0, 0]; f.w = [0, 0, 0]; f.landed = true;
      }
    }
  }

  private save(into: Float64Array): void {
    for (let i = 0; i < this.bodies.length; i++) {
      const b = this.bodies[i], o = i * STATE;
      const f = this.flakes.get(i);
      if (f) { into.set(f.p, o); into.set(f.q, o + 3); into.set(f.v, o + 7); into.set(f.w, o + 10); continue; }
      const last = this.last.get(i);
      if (last) { into.set(last, o); continue; }
      if (!b) { into[o + 6] = NaN; continue; }
      into.set(b.p, o); into.set(b.q, o + 3); into.set(b.v, o + 7); into.set(b.w, o + 10);
    }
  }

  /** Run the world forward to (at least) time t, pushed by `gas`. */
  advance(t: number, gas: Gas = STILL_AIR): void {
    while (this.t < t) {
      const t1 = this.t + this.dt;
      this.release(t1);
      if (this.world.bodies.length) {
        this.drag(gas, this.t);
        const vb = this.vBefore;
        for (let i = 0; i < this.bodies.length; i++) {
          const b = this.bodies[i];
          if (b && this.pieces[i]!.dusty) { vb[3 * i] = b.v[0]!; vb[3 * i + 1] = b.v[1]!; vb[3 * i + 2] = b.v[2]!; }
          else vb[3 * i] = NaN;
        }
        this.world.step(this.dt);
        const decay = Math.exp(-SPIN_DECAY * this.dt);
        for (const b of this.world.bodies) if (!b.asleep) { b.w[0]! *= decay; b.w[1]! *= decay; b.w[2]! *= decay; }
        this.knocks(t1);
      }
      if (this.flakes.size) this.flyFlakes(gas, this.t);
      [this.prev, this.cur] = [this.cur, this.prev];
      this.tPrev = this.t;
      this.t = t1;
      this.save(this.cur);
    }
  }

  /** Piece i at time t (between the last two states), or null before it is let go. */
  pose(i: number, t: number): PiecePose | null {
    const p = this.pieces[i]!;
    if (t < this.rel[i]! || t >= this.ends[i]!) return null;
    if (t > this.t + 1e-9 || t < this.tPrev - 1e-9) throw new Error(`debris is at ${this.tPrev.toFixed(4)}..${this.t.toFixed(4)} s, asked for ${t.toFixed(4)} s (advance it first; it only runs forward)`);
    const o = i * STATE, c = this.cur, q = this.prev;
    if (Number.isNaN(c[o + 6]!)) return { pos: p.pos, axes: p.axes, vel: p.vel, spin: p.spin };
    // (released during the last step: no earlier state to blend from)
    const s = Number.isNaN(q[o + 6]!) || this.t === this.tPrev ? 1 : Math.min(1, Math.max(0, (t - this.tPrev) / (this.t - this.tPrev)));
    const L = (k: number) => q[o + k]! + (c[o + k]! - q[o + k]!) * s;
    const P: Vec3 = [L(0), L(1), L(2)];
    // quaternion nlerp along the short way
    const sg = Number.isNaN(q[o + 6]!) ? 1 : Math.sign(q[o + 3]! * c[o + 3]! + q[o + 4]! * c[o + 4]! + q[o + 5]! * c[o + 5]! + q[o + 6]! * c[o + 6]!) || 1;
    const Lq = (k: number) => (Number.isNaN(q[o + 6]!) ? c[o + k]! : q[o + k]! * sg + (c[o + k]! - q[o + k]! * sg) * s);
    let qx = Lq(3), qy = Lq(4), qz = Lq(5), qw = Lq(6);
    const l = Math.hypot(qx, qy, qz, qw); qx /= l; qy /= l; qz /= l; qw /= l;
    const vel: Vec3 = [L(7), L(8), L(9)], spin: Vec3 = [L(10), L(11), L(12)];
    // back to the piece's own frame: A = Q R^T, centre = P - A com
    const r = this.rigs[i]!, A = mulM(mFromQuat(qx, qy, qz, qw), trM(r.R)), ac = mulMv(A, r.com);
    const pos: Vec3 = [P[0] - ac[0], P[1] - ac[1], P[2] - ac[2]];
    return { pos, axes: [[A[0]!, A[3]!, A[6]!], [A[1]!, A[4]!, A[7]!], [A[2]!, A[5]!, A[8]!]], vel: sub(vel, cross(spin, ac)), spin };
  }

  /** Every piece let go by t, posed, as one mesh with its motion field; masonry not yet let go, at rest. */
  mesh(t: number): Mesh {
    return debrisMesh(this.pieces, (i) => {
      const p = this.pieces[i]!;
      if (p.rest && t < p.release) return { pos: p.pos, axes: p.axes, vel: [0, 0, 0], spin: [0, 0, 0] };
      return this.pose(i, t);
    });
  }

  dispose(): void { this.world.dispose(); }
}

/** Pieces as one mesh, each at the pose `at` gives it (null: not drawn), with its rigid velocity field. */
export function debrisMesh(pieces: Piece[], at: (i: number) => PiecePose | null): Mesh {
  const b = new MeshBuilder();
  for (let i = 0; i < pieces.length; i++) {
    const p = pieces[i]!, ps = at(i);
    if (!ps) continue;
    const { pos, axes, vel, spin } = ps;
    const [u, v, n] = axes;
    // its velocity field: v(x) = vel + spin x (x - pos)
    b.motion = [...sub(vel, cross(spin, pos)), ...spin];
    b.push();
    b.xf = [u[0], v[0], n[0], pos[0], u[1], v[1], n[1], pos[1], u[2], v[2], n[2], pos[2]];
    b.material = p.material;
    if (p.rest && p.half) masonryBox(b, p);
    else if (p.rest && p.outline) {
      // a chip: one colour, from where it came off
      const s = b.vertexCount;
      prism(b, p.outline, -p.thickness / 2, p.thickness / 2, true, false);
      restAll(b, s, restMask(p.rest[0]), restMask(p.rest[1]));
    } else if (p.outline) prism(b, p.outline, -p.thickness / 2, p.thickness / 2, true, false);
    else if (p.half) box(b, [-p.half[0], -p.half[1], -p.half[2]], p.half, Math.min(p.half[0], p.half[1], p.half[2]) * 0.3);
    b.pop();
  }
  b.motion = null;
  return b.build();
}

const add3 = (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const normalize3 = (a: Vec3): Vec3 => { const l = Math.hypot(...a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };

/** A box of masonry in its own frame (its rest frame's axes): each face with its material by what it was --
 * the wall's outer face, its inner face, a joint it came away along (bed or collar) or a section across the
 * courses -- and its rest position on that face in the two vertex masks, so the shader draws the wall it was. */
function masonryBox(b: MeshBuilder, p: Piece): void {
  const [hx, hy, hz] = p.half!, [cx, cy, cz] = p.rest!, wall = p.wall ?? 0.5;
  const stone = p.material === M_RUBBLE_STONE;
  // face: normal axis, sign; the two rest coordinates on it (axis indices)
  const faces: [number, 1 | -1, number, number][] = [[2, 1, 0, 1], [2, -1, 0, 1], [0, 1, 2, 1], [0, -1, 2, 1], [1, 1, 0, 2], [1, -1, 0, 2]];
  const h = [hx, hy, hz], c = [cx, cy, cz];
  for (const [ax, sg, ua, va] of faces) {
    let mat: number;
    if (stone) mat = M_RUBBLE_STONE;
    else if (ax === 2) mat = sg > 0 ? (cz + hz > -0.003 ? M_RUBBLE_FACE : M_RUBBLE_JOINT) : (cz - hz < -wall + 0.003 ? M_RUBBLE_INNER : M_RUBBLE_JOINT);
    else mat = ax === 0 ? M_RUBBLE_SECTION : M_RUBBLE_JOINT;
    b.material = mat;
    const n: Vec3 = [0, 0, 0]; n[ax] = sg;
    // the face's corners, counter-clockwise from outside: along the other two axes
    const a1 = (ax + 1) % 3, a2 = (ax + 2) % 3;
    const ids: number[] = [];
    for (const [s1, s2] of [[-1, -1], [1, -1], [1, 1], [-1, 1]] as const) {
      const q: Vec3 = [0, 0, 0];
      q[ax] = sg * h[ax]!; q[a1] = s1 * h[a1]! * sg; q[a2] = s2 * h[a2]!;
      // (rest position: the face's two coordinates; on the outer and inner faces x and y, as the wall's)
      ids.push(b.vertex(q, n, restMask(c[ua]! + q[ua]!), restMask(c[va]! + q[va]!)));
    }
    b.tri(ids[0]!, ids[1]!, ids[2]!).tri(ids[0]!, ids[2]!, ids[3]!);
  }
}

/** Set the rest masks of every vertex from `start` on. */
function restAll(b: MeshBuilder, start: number, w: number, c: number): void {
  for (let v = start; v < b.vertexCount; v++) b.setMasks(v, w, c);
}
