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
import { car, gantryCrane, lighthouse, roofClutter, trees, type TreeProto } from "../geometry/harbour.js";
import { DRESSED_BUILDING, type Dressing } from "@stonelab/physics/liquid/scene";
import { brickBuilding, buildingDepth, buildingWidth, blastPlan, blastPieces, blastStatics, buildingHeight, intactBlastWindows, MILL, type Blast, type BlastPlan, type BuildingMesh, type BuildingSpec } from "../geometry/building.js";
import type { Piece } from "../geometry/shatter.js";
import { DebrisSim, type Gas } from "../geometry/debris.js";
import { MeshBuilder } from "../geometry/mesh.js";
import { BOOT_TOP, setRigidMotion, type ShipMeshes } from "../geometry/ship.js";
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
  /** Uniform scale (default 1; 0.02 in a 1:50 set) of the container itself; `at` and `lift` stay in world units. */
  scale?: number;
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

/** One placed instance: a turn about y (or, given `rot`, any turn: a quaternion x, y, z, w) and a
 * translation, and its 12 material parameters (paint rgb, seed; weathering x4; an extra vec4 per material
 * family). */
export interface Placed {
  built: Built;
  at: [number, number, number];
  yaw: number;
  rot?: readonly number[];
  params: number[];
  /** Uniform scale, object -> world (default 1): real-size meshes in a scale model's set (1:50 -> 0.02).
   * Folded into the world -> object rows, so rays keep their t and normals only need normalizing. */
  scale?: number;
}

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
    out.push({ built: b, at: [p.at[0], p.lift ?? 0, p.at[1]], yaw: p.yaw ?? 0, scale: p.scale, params: [...(p.color ?? [0.3, 0.06, 0.035]), p.seed ?? 0, p.rust ?? 0.5, p.dirt ?? 0.5, p.fade ?? 0.3, p.highCube ? 2.896 : 2.591, 0, 0, 0, 0] });
  }
  return out;
}

/** A scene's set dressing (physics liquid/scene.ts Dressing) as instances: real-size buildings (the brick mill
 * generator, sized to each footprint, with roof clutter), containers, cranes and trees (grown prototypes if given,
 * geometry/harbour.ts trees), scaled into the scene. A building is DRESSED_BUILDING's, as the scene's solids for it
 * are (physics liquid/scene.ts dressedBuildingSolids): its walls 0.6 m (real) outside its footprint, its parapet's top
 * at the dressing's top. */
export function dressingPlacements(d: Dressing, cache: Map<string, Built> = new Map(), log?: (s: string) => void, treeProtos?: TreeProto[]): Placed[] {
  const k = d.scale, out: Placed[] = [];
  const built = (key: string, make: () => Mesh) => {
    let b = cache.get(key);
    if (!b) {
      const t0 = performance.now();
      b = prepareMesh(make());
      cache.set(key, b);
      log?.(`set mesh ${key}: ${b.mesh.indices.length / 3} triangles, ${(performance.now() - t0).toFixed(0)} ms`);
    }
    return b;
  };
  const e = DRESSED_BUILDING.outset;
  const sashes: [number, number, number][] = [[0.05, 0.12, 0.08], [0.6, 0.6, 0.56], [0.08, 0.1, 0.2], [0.3, 0.08, 0.05], [0.5, 0.48, 0.42]];
  for (const bd of d.buildings ?? []) {
    const [x0, z0, x1, z1] = bd.footprint;
    const [along, across] = bd.yaw === 0 ? [x1 - x0, z1 - z0] : [z1 - z0, x1 - x0];
    const W = along / k + 2 * e, D = across / k + 2 * e;
    const h = bd.seed % 5;
    // (the storeys fill the wall exactly: the parapet's top, 1.25 m over them (building.ts), is the dressing's top,
    // and the roof DRESSED_BUILDING.roofDrop under it, as the scene's solids have them)
    const wall = (bd.top - bd.base) / k - 1.25;
    const storeys = Math.max(2, Math.round(wall / (3.2 + 0.1 * h)));
    const storeyHeight = wall / storeys;
    const bays = Math.max(2, Math.round(W / (3.3 + 0.15 * (bd.seed % 4))));
    const bayWidth = W / bays;
    const spec: BuildingSpec = {
      bays, sideBays: Math.max(2, Math.floor(D / bayWidth)), bayWidth, depth: D,
      storeys, storeyHeight,
      wall: 0.5, reveal: 0.16, windowWidth: Math.min(bayWidth - 1.2, 1.2 + 0.12 * h), sill: 0.85, head: storeyHeight - 0.75,
      panes: h % 2 ? [2, 3] : [3, 3], plinth: 0.6, seed: bd.seed,
    };
    // the building, and the clutter on its roof (1 m under the parapet's top)
    const b = built(`building:${JSON.stringify(spec)}`, () =>
      new MeshBuilder().merge(brickBuilding(spec).mesh).merge(roofClutter(buildingWidth(spec), buildingDepth(spec), buildingHeight(spec) + 0.25, bd.seed)).build(),
    );
    const at: [number, number, number] = bd.yaw === 0 ? [x0 - e * k, bd.base, z1 + e * k] : [x1 + e * k, bd.base, z1 + e * k];
    out.push({ built: b, at, yaw: bd.yaw, scale: k, params: [...sashes[bd.seed % sashes.length]!, bd.seed, 0, 0.5 + 0.1 * h, bd.render ?? 0, buildingHeight(spec), 0, 0, 0, 0] });
  }
  out.push(...containerPlacements((d.containers ?? []).map((c) => ({ at: c.at, lift: c.lift, yaw: c.yaw, length: 40 as const, color: c.color, seed: c.seed, rust: 0.4, dirt: 0.5, fade: 0.35, scale: k })), cache, log));
  for (const l of d.lighthouses ?? []) {
    const m = lighthouse(l.height, l.radius);
    const key = `lighthouse:${l.height}:${l.radius}`;
    out.push({ built: built(`${key}:white`, () => m.white), at: l.at, yaw: 0, scale: k, params: [0.72, 0.71, 0.67, 5, 0.15, 0.35, 0.2, l.height, 0, 0, 0, 0] });
    out.push({ built: built(`${key}:bands`, () => m.bands), at: l.at, yaw: 0, scale: k, params: [...l.bands, 6, 0.2, 0.35, 0.25, l.height, 0, 0, 0, 0] });
  }
  for (const c of d.cranes ?? []) {
    const b = built(`crane:${JSON.stringify(c)}`, () => gantryCrane({ legX: c.legX, legZ: c.legZ, height: c.height, boom: c.boom }));
    out.push({ built: b, at: c.at, yaw: 0, scale: k, params: [...c.color, 3, 0.25, 0.4, 0.3, c.height, 0, 0, 0, 0] });
  }
  if (d.trees?.length) {
    const b = built(`trees:${d.trees.length}:${treeProtos?.length ?? 0}`, () => trees(d.trees!.map((t) => ({ at: [t.at[0] / k, t.at[1] / k, t.at[2] / k], height: t.height })), 7, treeProtos));
    out.push({ built: b, at: [0, 0, 0], yaw: 0, scale: k, params: [0.05, 0.085, 0.03, 9, 0, 0.15, 0.1, 12, 0, 0, 0, 0] });
  }
  return out;
}

/** An instance's object -> world rotation (rows): its quaternion, else its turn about y. */
function rotationOf(p: Pick<Placed, "rot" | "yaw">): number[][] {
  if (p.rot) {
    const [x, y, z, w] = [p.rot[0]!, p.rot[1]!, p.rot[2]!, p.rot[3]!];
    return [
      [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ];
  }
  const a = (p.yaw * Math.PI) / 180;
  const c = Math.cos(a), s = Math.sin(a);
  return [[c, 0, s], [0, 1, 0], [-s, 0, c]];
}

/** A ship's paints (linear): topsides, bottom, deck, house, gear; weathering per part. */
export interface ShipLook {
  topsides?: [number, number, number]; bottom?: [number, number, number]; deck?: [number, number, number]; house?: [number, number, number]; gear?: [number, number, number];
  rust?: number; dirt?: number; seed?: number;
  /** The lamps' radiance (working floods and navigation lights; 0: off). Default 400. */
  lights?: number;
  /** Wet paint, 0..1 (darker and glossy: a ship in a gale is streaming); the hull and deck take this, the
   * house and gear less. Default 0. */
  wet?: number;
  /** The nets', floats' and fish boxes' colour (the gear's clutter). Default a faded green. */
  net?: [number, number, number];
}

/** A ship's parts (geometry/ship.ts), built once. */
/** A lamp as a point light for the tracer (ShipSet.lampsAt). */
export interface PointLamp { at: [number, number, number]; face: [number, number, number]; colour: [number, number, number]; beam: number }
/** The lamp materials' colours (meshSurface's, mat 30-33). */
const LAMP_COLOURS: Record<number, [number, number, number]> = { 30: [1, 0.86, 0.66], 31: [1, 0.08, 0.04], 32: [0.05, 1, 0.35], 33: [1, 0.95, 0.88] };

export class ShipSet {
  readonly parts: { built: Built; paint: [number, number, number]; rust: number; dirt: number; fade: number; height: number; lights: number; wet: number; grime: [number, number] }[];
  constructor(readonly ship: ShipMeshes, look: ShipLook = {}) {
    // (light weathering: the container material's rust and touch-up patches are sized for a 6 m box, and
    // read as blocks across a 40 m hull)
    const r = look.rust ?? 0.22, d = look.dirt ?? 0.4;
    const lights = look.lights ?? 400;
    const wet = look.wet ?? 0;
    // the heights (hull frame) grime gathers up from on the plating: the deck under the house and the first
    // tier's roof (water and dirt run down to each deck level and stand there); 0: none
    const tiers = ship.vessel.tiers();
    const houseGrime: [number, number] = [tiers[0] ? tiers[0].bottom + 0.3 : 0, tiers[1] ? tiers[0]!.top : 0];
    // the topsides darken down to the boot top (the waterline's scum, paint that is always wet); the bottom
    // takes the boot top's height for its band of fouling under it
    const boot: [number, number] = [ship.vessel.spec.draft + BOOT_TOP, 0];
    const part = (m: Mesh, paint: [number, number, number], rust: number, dirt: number, fade: number, wetness: number, grime: [number, number] = [0, 0]) => {
      const built = prepareMesh(m);
      return { built, paint, rust, dirt, fade, height: built.hi[1]! - built.lo[1]!, lights, wet: wet * wetness, grime };
    };
    this.parts = [
      part(ship.topsides, look.topsides ?? [0.016, 0.022, 0.04], r, d, 0.08, 1, boot),
      part(ship.bottom, look.bottom ?? [0.16, 0.05, 0.034], r * 0.6, d * 1.2, 0.05, 1, boot),
      part(ship.deck, look.deck ?? [0.06, 0.075, 0.06], r * 1.5, d * 1.3, 0.1, 1),
      part(ship.house, look.house ?? [0.1, 0.088, 0.068], r * 0.8, d, 0.06, 0.6, houseGrime),
      part(ship.gear, look.gear ?? [0.5, 0.13, 0.02], r * 1.5, d, 0.1, 0.8),
      ...(ship.net ? [part(ship.net, look.net ?? [0.09, 0.16, 0.1], r * 0.3, d * 1.5, 0.2, 0.9)] : []),
    ];
  }
  /** The lamps as point lights at a pose (as `place`): world position, the way each faces, its colour times
   * its intensity (the lens's radiance times its area: what it gives off along its axis, per steradian), and
   * its beam (a cosine power: floods throw forward, navigation lights all round their side). */
  lampsAt(p: ArrayLike<number>, q: ArrayLike<number>): PointLamp[] {
    const R = rotationOf({ rot: Array.from(q) as number[], yaw: 0 });
    const cg = this.ship.vessel.cg;
    const mul = (v: ArrayLike<number>) => [0, 1, 2].map((k) => R[k]![0]! * v[0]! + R[k]![1]! * v[1]! + R[k]![2]! * v[2]!);
    const lit = this.parts[0]!.lights;
    return this.ship.lamps.map((l) => {
      const r = mul([l.at[0] - cg[0], l.at[1] - cg[1], l.at[2] - cg[2]]);
      const col = LAMP_COLOURS[l.kind] ?? [1, 1, 1];
      const area = l.kind === 30 ? 0.13 : 0.06;
      return { at: [p[0]! + r[0]!, p[1]! + r[1]!, p[2]! + r[2]!], face: mul(l.face) as [number, number, number], colour: col.map((c) => c * lit * area) as [number, number, number], beam: l.kind === 30 ? 3 : 0.5 };
    });
  }
  /** The parts placed at a pose: the centre of gravity at `p` (world), turned by `q`, moving at v and
   * spinning at w (world; for the motion blur; omit for still). */
  place(p: ArrayLike<number>, q: ArrayLike<number>, v: ArrayLike<number> = [0, 0, 0], w: ArrayLike<number> = [0, 0, 0], seed = 7): Placed[] {
    q = Array.from(q);
    const cg = this.ship.vessel.cg;
    // the hull frame's origin in the world: p - R cg
    const R = rotationOf({ rot: q as number[], yaw: 0 });
    const at = [0, 1, 2].map((k) => p[k]! - (R[k]![0]! * cg[0] + R[k]![1]! * cg[1] + R[k]![2]! * cg[2])) as [number, number, number];
    return this.parts.map((pt, i) => {
      setRigidMotion(pt.built.mesh, cg, q, v, w);
      pt.built.speed = topSpeed(pt.built.mesh);
      return { built: pt.built, at, yaw: 0, rot: q as number[], params: [...pt.paint, seed + i, pt.rust, pt.dirt, pt.fade, pt.height, pt.lights, pt.wet, ...pt.grime] };
    });
  }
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
      const t = p.at;
      const sc = p.scale ?? 1;
      // object -> world: scale by sc, R, then translate; world -> object: R^T (x - t) / sc
      const R = rotationOf(p);
      const rows = [0, 1, 2].map((k) => [R[0]![k]!, R[1]![k]!, R[2]![k]!, -(R[0]![k]! * t[0] + R[1]![k]! * t[1] + R[2]![k]! * t[2])].map((v) => v / sc));
      for (const x of [b.lo[0]!, b.hi[0]!]) for (const y of [b.lo[1]!, b.hi[1]!]) for (const z of [b.lo[2]!, b.hi[2]!]) {
        const w = [0, 1, 2].map((r) => sc * (R[r]![0]! * x + R[r]![1]! * y + R[r]![2]! * z) + t[r]!);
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
  emit: vec3f,  // radiance it gives off (lamps; 0 elsewhere)
  glow: vec3f,  // dim light it gives off without ending the path (a lit room behind a window)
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
  s.emit = vec3f(0.0);
  if (mat >= 30u && mat <= 33u) {
    // lamps (a ship's working floods and navigation lights): a lens over the lamp, giving off its
    // colour times the instance's lamp radiance (params[8])
    let lit = mInst[base + 7u].x;
    var col = vec3f(1.0, 0.86, 0.66);                 // 30: sodium-warm flood
    if (mat == 31u) { col = vec3f(1.0, 0.08, 0.04); }   // port sidelight
    if (mat == 32u) { col = vec3f(0.05, 1.0, 0.35); }   // starboard sidelight
    if (mat == 33u) { col = vec3f(1.0, 0.95, 0.88); }   // masthead
    s.emit = col * lit;
    s.alb = vec3f(0.02);
    s.f0 = vec3f(0.04);
    s.rough = 0.1;
    return s;
  }
  if (mat == 34u) {
    // a ship's window: dark glass, mirror-smooth and wet, the sky in it; the room behind lit a dim warm
    // amber (a wheelhouse keeps its lights low), brighter low in the pane where the consoles are
    let wseed = i32(mInst[base + 5u].w) * 17 + 51;
    let low = 1.0 - smoothstep(0.0, 0.9, fract(po.y));
    s.alb = vec3f(0.006, 0.007, 0.008);
    s.f0 = vec3f(0.045);
    s.rough = 0.03;
    s.glow = vec3f(1.0, 0.58, 0.26) * mInst[base + 7u].x * 0.00012 * (0.2 + 1.6 * low * low) * (0.6 + 0.8 * mFbm(po * 1.5, wseed, 2));
    return s;
  }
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
  if (mat >= 8u && mat != 35u && mat != 36u) { return buildingSurface(s, mat, i, po, nObj, wear, cav); }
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

  // (ship plating: the plates dished between the frames, as a slope for the bump below; a hull's bottom: the
  // water sheeting off it)
  var dent = vec3f(0.0);
  var sheet = 0.0;
  if (mat == 35u) {
    // a ship's plating: welded panels (dark seam lines, the plate between them a shade off), rust weeping
    // from the seams and from fittings and running down, salt dried in pale streaks; the edge wear and
    // the creases rust as on everything else (rust, from wear and cav: not the container's rails and runs)
    let alongS = select(po.x, po.z, abs(nObj.x) > 0.7);
    let pw = vec2f(2.4, 1.3);
    let pc = vec2f(alongS, po.y) / pw;
    let pf = fract(pc);
    let pid = floor(pc);
    let ph2 = rHash(i32(pid.x), i32(pid.y), seed, 91);
    let tone = f32(ph2 & 255u) / 255.0;
    let seamD = min(min(pf.x, 1.0 - pf.x) * pw.x, min(pf.y, 1.0 - pf.y) * pw.y);
    let seamL = (1.0 - smoothstep(0.004, 0.03, seamD)) * vert;
    // weeping: thin stretched streaks hanging down from the seam above, and from a fitting or two per panel
    let dTop = (1.0 - pf.y) * pw.y;
    let streakN = mFbm(vec3f(alongS * 4.0, po.y * 0.5, 3.0), seed + 61, 3);
    let fx = (f32((ph2 >> 8u) & 255u) / 255.0) * pw.x;
    let fitting = (1.0 - smoothstep(0.02, 0.12, abs(pf.x * pw.x - fx))) * step(0.55, f32((ph2 >> 16u) & 255u) / 255.0);
    let weep = clamp(smoothstep(0.6, 0.84, streakN) * exp(-dTop / 0.6) * 0.7 + fitting * exp(-dTop / 1.4) * (0.4 + 0.6 * streakN), 0.0, 1.0) * vert;
    let salt = smoothstep(0.62, 0.86, mFbm(vec3f(alongS * 1.5, po.y * 0.4, 7.0), seed + 71, 3)) * vert * (0.4 + 0.6 * blotch);
    var col = paint.rgb * (0.8 + 0.3 * blotch) * (0.9 + 0.2 * fine) * (0.9 + 0.2 * tone);
    col = mix(col, col * 0.45, seamL * 0.8);
    // (on dark paint the stains stay faint: a black hull shows its rust and salt as a sheen, not stripes)
    let lumP = clamp(dot(paint.rgb, vec3f(0.3, 0.6, 0.1)) * 3.0 + 0.2, 0.2, 1.0);
    col = mix(col, vec3f(0.2, 0.08, 0.03) * (0.7 + 0.6 * fine), weep * (0.3 + 0.7 * rustAmt) * lumP);
    col = mix(col, col * 1.4 + vec3f(0.01), salt * 0.6);
    // grime gathered up from a deck level (the house: the deck under it and the first tier's roof):
    // dark and oily at the foot, fading over a metre or so, ragged along its top edge
    let gb = mInst[base + 7u].zw;
    var grime = 0.0;
    if (gb.x > 0.0) { grime = exp(-max(po.y - gb.x, 0.0) / 0.9); }
    if (gb.y > 0.0 && po.y > gb.y - 0.05) { grime = max(grime, 0.75 * exp(-(po.y - gb.y) / 0.6)); }
    grime = clamp(grime * (0.55 + 0.6 * streakN) * (0.8 + 0.4 * blotch), 0.0, 1.0) * vert;
    col = mix(col, vec3f(0.03, 0.026, 0.02) * (0.8 + 0.4 * fine), grime * 0.8);
    // rust runs from the freeing ports and the hawse (the mesh's wear streaks under them): orange-brown,
    // broken up and narrowing as they run down; strong enough to read on the dark hull
    let runK = mFbm(vec3f(alongS * 5.0, po.y * 0.3, 5.0), seed + 81, 3);
    let portRun = smoothstep(0.22, 0.6, wear) * smoothstep(0.4, 0.62, runK + 0.15 * wear) * vert;
    col = mix(col, mix(vec3f(0.09, 0.035, 0.015), vec3f(0.24, 0.09, 0.03), fine) * (0.7 + 0.5 * grain), portRun * 0.85);
    // the plates dished between frames and seams ("hungry horse"): catches the light at a low angle
    let dd = (0.012 + 0.02 * tone) * vert;
    let sa = sin(3.14159 * pf.x); let sb = sin(3.14159 * pf.y);
    let ga = dd * 3.14159 / pw.x * cos(3.14159 * pf.x) * sb;
    let gv = dd * 3.14159 / pw.y * sa * cos(3.14159 * pf.y);
    dent = select(vec3f(ga, gv, 0.0), vec3f(0.0, gv, ga), abs(nObj.x) > 0.7);
    let chip = smoothstep(0.5, 0.8, wear * (0.4 + fine)) * (1.0 - smoothstep(0.2, 0.5, portRun));
    col = mix(col, vec3f(0.2, 0.19, 0.18), chip * 0.5);
    s.alb = col;
    s.rough = mix(0.4, 0.7, clamp(fadeAmt * blotch * 1.2 + salt * 0.4 + weep * 0.3, 0.0, 1.0));
    rust = clamp((smoothstep(0.3, 0.8, wear * (0.5 + rustN)) + smoothstep(0.45, 0.9, cav) * smoothstep(0.35, 0.65, rustN)) * rustAmt * smoothstep(0.25, 0.6, rustF + 0.3 * rustAmt), 0.0, 1.0);
    dirt = clamp(cav * 0.5 * dirtAmt, 0.0, 1.0);
  } else if (mat == 36u) {
    // a hull's bottom: antifouling, a dull oxide red, uneven; fouling in a band under the boot top (slime and
    // weed, thickest just under it, in patches); scrapes along it where quays, fenders and the trawl wire
    // rubbed through to primer and bare steel; and streaming wet, the water sheeting off it in runs
    let bootY = mInst[base + 7u].z;
    let alongB = select(po.x, po.z, abs(nObj.x) > 0.7);
    var col = paint.rgb * (0.72 + 0.55 * blotch) * (0.85 + 0.3 * fine);
    col = mix(col, vec3f(dot(col, vec3f(0.33))), 0.15);
    let dB = max(bootY - po.y, 0.0);
    let foulN = mFbm(po * vec3f(1.3, 3.5, 1.3), seed + 91, 4);
    let foul = smoothstep(0.4, 0.62, foulN + 0.4 * exp(-dB / 0.3)) * exp(-dB / 0.6) * step(0.0, bootY) * vert;
    col = mix(col, mix(vec3f(0.035, 0.045, 0.02), vec3f(0.09, 0.1, 0.04), fine), foul * 0.9);
    let scrN = mFbm(vec3f(alongB * 0.22, po.y * 6.5, 9.0), seed + 95, 4);
    let scrape = smoothstep(0.6, 0.72, scrN) * smoothstep(0.35, 0.6, fine + 0.25 * blotch) * vert;
    col = mix(col, mix(vec3f(0.16, 0.15, 0.14), vec3f(0.2, 0.085, 0.035), smoothstep(0.4, 0.7, rustN)), scrape * 0.8);
    s.alb = col;
    s.rough = mix(0.62, 0.85, foul);
    rust = clamp(rust * 0.5 + scrape * 0.4 * smoothstep(0.45, 0.7, rustN), 0.0, 1.0);
    dirt = 0.0;
    sheet = smoothstep(0.45, 0.7, mFbm(vec3f(alongB * 2.5, po.y * 0.25, 13.0), seed + 97, 3)) * (1.0 - foul * 0.6);
  } else if (mat <= 2u) {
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
  // wet (params[9]: a ship in a gale is streaming): a film of water over everything darkens it and takes the
  // roughness down to the water's, broken up a little where it runs off
  let wet = mInst[base + 7u].y;
  if (wet > 0.0) {
    s.alb = s.alb * mix(1.0, 0.5, wet);
    s.rough = mix(s.rough, 0.06 + 0.12 * fine, wet * (0.75 + 0.25 * blotch));
    s.f0 = max(s.f0, vec3f(0.02 * wet));
  }
  // a hull's bottom out of the sea: all of it wet, the water sheeting off it glassy in the runs
  if (mat == 36u) {
    s.rough = mix(min(s.rough, 0.22), 0.03, sheet);
    s.alb = s.alb * mix(1.0, 0.8, sheet);
    s.f0 = max(s.f0, vec3f(0.025));
  }
  // bump: orange peel in the paint, pitting and scale in the rust (a noise gradient, object space)
  let amp = 0.012 + 0.05 * rust;
  let fq = 40.0 + 60.0 * rust;
  let e = 0.5 / fq;
  let n0 = rNoise3(seed + 41, po * fq);
  let gx = rNoise3(seed + 41, (po + vec3f(e, 0.0, 0.0)) * fq) - n0;
  let gy = rNoise3(seed + 41, (po + vec3f(0.0, e, 0.0)) * fq) - n0;
  let gz = rNoise3(seed + 41, (po + vec3f(0.0, 0.0, e)) * fq) - n0;
  var gObjB = vec3f(gx, gy, gz) / 0.5 * amp;
  gObjB = gObjB + dent;
  gObjB = gObjB - nObj * dot(gObjB, nObj);
  let gW = r0 * gObjB.x + r1 * gObjB.y + r2 * gObjB.z;
  s.n = normalize(s.n - gW * sign(dot(s.n, n)));
  if (dot(s.n, s.ng) < 0.05) { s.n = s.ng; }
  return s;
}


// --- the brick mill (geometry/building.ts): materials 8..17. Instance: paint = sash paint + seed;
// wx = (soot 0..1 over time, dirt, render coat 0..1 (paint over the brick), height); ex = the scorched span (x0, x1 along the front, sill, head).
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
    // a painted render over the brick (wx.z: 0 bare, 1 rendered), its colour picked by the seed from a
    // harbour town's limewash palette, lightly blotched, streaked, and flaking back to the brick in a few broad patches, most of them low down
    if (mat == 8u && wx.z > 0.0) {
      let pick = mHash4(seed, 3, 11, 29);
      var wash = vec3f(0.74, 0.7, 0.6);
      if (pick.x < 0.2) { wash = vec3f(0.72, 0.56, 0.32); }
      else if (pick.x < 0.4) { wash = vec3f(0.62, 0.66, 0.66); }
      else if (pick.x < 0.55) { wash = vec3f(0.66, 0.42, 0.3); }
      else if (pick.x < 0.7) { wash = vec3f(0.78, 0.76, 0.7); }
      // (mostly sound: a few broad patches gone, more of it low down where the damp gets in)
      let flake = smoothstep(0.74, 0.84, mFbm(po * 1.1, seed + 37, 4) + 0.4 * low);
      let rendered = wash * (0.9 + 0.14 * blotch) * (0.95 + 0.07 * fine) * (1.0 - 0.2 * runs);
      let keep = wx.z * (1.0 - flake);
      s.alb = mix(col, rendered, keep);
      s.rough = mix(s.rough, 0.9, keep);
      bump = bump * (1.0 - keep);
    }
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

/** The debris a scene's flood carries (physics liquid/scene.ts Dressing.debris), drawn at its bodies' poses each
 * frame: 40 ft containers, cars (geometry/harbour.ts car) and boats (a ShipSet's parts, repainted per boat), real
 * size, scaled into the scene. Meshes are shared between bodies, so debris has no motion blur. */
export class DebrisSet {
  private readonly cache = new Map<string, Built>();
  constructor(
    readonly debris: NonNullable<Dressing["debris"]>,
    readonly scale: number,
    private readonly boat: ShipSet | null = null,
    /** A boat's box centre in its hull frame (real m: midships, half its depth up from the keel). */
    private readonly boatCentre: [number, number, number] = [0, 1.2, 0],
    log?: (s: string) => void,
  ) {
    for (const d of debris) {
      if (d.kind === "container") this.get(`container:${d.seed % 3}`, () => shippingContainer({ length: 40, seed: 1 + (d.seed % 3) }), log);
      if (d.kind === "car") this.get(`car:${d.seed % 4}`, () => car(d.seed % 4), log);
    }
  }
  private get(key: string, make: () => Mesh, log?: (s: string) => void): Built {
    let b = this.cache.get(key);
    if (!b) {
      const t0 = performance.now();
      b = prepareMesh(make());
      this.cache.set(key, b);
      log?.(`debris mesh ${key}: ${b.mesh.indices.length / 3} triangles, ${(performance.now() - t0).toFixed(0)} ms`);
    }
    return b;
  }
  /** Every piece at its body's pose: `pose(i)` gives body i's centre (scene m) and orientation (x, y, z, w). */
  place(pose: (body: number) => { p: ArrayLike<number>; q: ArrayLike<number> }): Placed[] {
    const k = this.scale, out: Placed[] = [];
    for (const d of this.debris) {
      const { p, q } = pose(d.body);
      const rot = Array.from(q);
      const R = rotationOf({ rot, yaw: 0 });
      // the mesh's origin: the body's centre less the turned offset of that centre in the mesh (real m, scaled)
      const from = (c: readonly number[]) => [0, 1, 2].map((r) => p[r]! - k * (R[r]![0]! * c[0]! + R[r]![1]! * c[1]! + R[r]![2]! * c[2]!)) as [number, number, number];
      if (d.kind === "container") {
        out.push({ built: this.cache.get(`container:${d.seed % 3}`)!, at: from([0, 2.591 / 2, 0]), yaw: 0, rot, scale: k, params: [...d.color, d.seed, 0.55, 0.5, 0.3, 2.591, 0, 0, 0, 0] });
      } else if (d.kind === "car") {
        out.push({ built: this.cache.get(`car:${d.seed % 4}`)!, at: from([0, 0.75, 0]), yaw: 0, rot, scale: k, params: [...d.color, d.seed, 0.08, 0.3, 0.15, 1.5, 0, 0, 0, 0] });
      } else if (this.boat) {
        const at = from(this.boatCentre);
        this.boat.parts.forEach((pt, i) => {
          const paint = i === 0 ? d.color : pt.paint;
          out.push({ built: pt.built, at, yaw: 0, rot, scale: k, params: [...paint, d.seed * 5 + i, pt.rust * 1.4, pt.dirt, pt.fade, pt.height, 0, 0, 0, 0] });
        });
      }
    }
    return out;
  }
}
