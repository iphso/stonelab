import { createStorageBuffer, type BoundKernel, type PipelineCache } from "webgpu-compute-kit";
import { RigidWorld, staticPlane, type Body } from "../rigid/world";
import { box as boxShape, type Shape } from "../rigid/shapes";
import { rotate, rotateInv } from "../rigid/math";
import type { Vessel } from "../rigid/vessel";
import { FloatingHull, HeightGrid } from "./floating.js";
import { SAMPLE_WGSL } from "./shaders.js";
import type { GridLayout } from "./scene.js";
import type { ShaderConfig } from "./shaders.js";

/**
 * Moving solids in the liquid (two-way coupling): rigid bodies the water pushes and that push the
 * water -- a ship in a storm sea, debris in a tsunami, a boulder dropped into a lake.
 *
 * Each step (FlipSolver.encodeStep, with `bodies` on the scene):
 *
 *   1. The CPU steps the bodies (a RigidWorld, rigid/world.ts) by dt under gravity and the water's force
 *      read back from the step before, and writes each one's pose and velocity into the step's uniforms
 *      (Params.bodies, BODY_VEC4 vec4s a body: centre + bounding radius, orientation, velocity, spin,
 *      and the cell region its faces must be recomputed over).
 *   2. Every kernel's `sceneSdf` is the static solids' field and the bodies' (each a body-frame field --
 *      bodyShapeWgsl: a box, a vessel's hull -- evaluated in its frame, behind a bounding-sphere test).
 *      The apertures (each face's open fraction) are recomputed over each body's region: the cells its
 *      box covered last step and covers now, so faces it left open up again.
 *   3. The solid's velocity is the boundary condition where it covers a face (shaders.ts solidVelocity):
 *      the pressure solve's divergence counts the flux through a face's closed part at the solid's
 *      normal velocity (Batty, Bertails & Bridson 2007's solid term, moving), closed faces carry the
 *      solid's velocity, and particles stop moving into a solid relative to it. The narrow band keeps
 *      particles round every body (narrowband.ts): it moves through particle-carried water only.
 *   4. After the pressure solve the force and torque on each body are summed on the GPU: each liquid
 *      cell's pressure on the closed part of each of its faces, the adjoint of step 3's flux term (so
 *      the hydrostatic force on a body at rest is exactly what its displaced cells weigh), reduced per
 *      workgroup and then per body, and read back with the step's max speed.
 *
 * The force is a step late (explicit coupling): a body lighter than the water it moves with (added mass
 * past its own) oscillates out of hand that way. The CPU step carries an artificial added mass m_a
 * (`addedMass` x the water a body displaces): (m + m_a) a = m g + F + m_a a_prev, the extra inertia
 * cancelling once the motion is smooth (the true added mass is in F, from the water itself).
 */

/** vec4s per body in Params.bodies. */
export const BODY_VEC4 = 6;

type Vec3 = [number, number, number];
type Quat = [number, number, number, number];

/** A body's shape in its own frame (centre of mass at the origin). */
export interface BodyShape {
  /** One WGSL function per distinct shape (key): `fn <key>(p: vec3f) -> f32`, the body-frame distance. */
  key: string;
  wgsl: string;
  /** The same field on the CPU. */
  sdf: (x: number, y: number, z: number) => number;
  /** Body-frame box around the solid (for the regions) and its bounding radius about the origin. */
  lo: Vec3;
  hi: Vec3;
  radius: number;
  /** Its surface as triangles (body frame, outward winding): the skin the drag force model integrates over. */
  skin?: { positions: Float64Array; indices: Uint32Array };
}

export interface BodySpec {
  name: string;
  shape: BodyShape;
  /** The rigid body's shape (mass properties per unit density; contacts) and its density (kg/m^3). */
  rigid: Shape;
  density: number;
  /** The water's density (kg/m^3) for the force: the solver works in kinematic pressure. */
  waterDensity: number;
  /** The volume of water the body displaces floating (or all of it, sunk): sizes the added mass. */
  displaced: number;
  position: Vec3;
  rotation?: Quat;
  velocity?: Vec3;
  spin?: Vec3;
  /** Artificial added mass (see the file comment), a multiple of the displaced water's mass. Default 1. */
  addedMass?: number;
  /** A ship under way: thrust (N) along its +x at a point (body frame), and a heading held (radians from
   * +x towards +z) by a yaw torque (kp per radian of error, kd per rad/s). */
  helm?: {
    thrust: number; at: Vec3; heading: number | null; kp: number; kd: number;
    /** Hold station: the engine works to keep the ship at `x, z` (world) along its heading -- thrust +
     * gain x the distance short of it - damping x the speed along the heading, ahead or astern up to
     * `max` (N) -- as a ship hove to head to sea does, and its thrusters across it the same way up to a
     * third of that. Without it the thrust is constant. */
    hold?: { x: number; z: number; gain: number; damping: number; max: number };
  };
  /** A ship's lines (rigid/vessel.ts), for renderers to build it from. */
  vessel?: Vessel;
  /** Bounds on the body's motion, applied after every rigid step: its speed (m/s) and spin (rad/s) capped, its
   * spin damped by e per 1/spinDamping s. A backstop against a blow-up (BodyCoupling counts how often they
   * clamp: limitHits); a body that rides them reads as stuck. Default: none. */
  limits?: { speed?: number; spin?: number; spinDamping?: number };
  /**
   * The water's force on the body. "pressure" (the default): the solver's pressure on the faces it closes, two-way
   * consistent, for bodies many cells across (a ship). "drag": for small bodies a few cells across, where the
   * pressure's sum is noisy and its torque a step late -- FloatingHull's model (floating.ts) on the body's skin
   * against the simulated water round it (each column's liquid top, from the solver's cells and pressure, and the
   * grid's velocity there, read back each step): hydrostatic pressure under that surface, form drag, wave
   * radiation and skin friction, at the body's pose and velocity of the moment, every rigid substep. The body
   * still moves the water through the boundary condition either way; only the force on it differs. A "drag" body
   * takes no artificial added mass (addedMass defaults to 0) and needs `shape.skin`.
   */
  force?: "pressure" | "drag";
  /** The drag model's coefficients (FloatOptions: cd form drag, cf skin friction, radiation m/s). */
  drag?: { cd?: number; cf?: number; radiation?: number };
}

const f = (v: number) => {
  const s = `${+v.toPrecision(9)}`;
  return /[.e]/.test(s) ? s : `${s}.0`;
};

/** A box of half-extents `half` (m), rounded by `round`. */
export function boxBodyShape(half: Vec3, round = 0): BodyShape {
  const key = `bodyBox_${half.map((h) => Math.round(h * 1e4)).join("_")}_${Math.round(round * 1e4)}`;
  return {
    key,
    wgsl: `fn ${key}(p: vec3f) -> f32 {
  let d = abs(p) - vec3f(${f(half[0] - round)}, ${f(half[1] - round)}, ${f(half[2] - round)});
  return length(max(d, vec3f(0.0))) + min(max(d.x, max(d.y, d.z)), 0.0) - ${f(round)};
}`,
    sdf: (x, y, z) => {
      const d = [Math.abs(x) - (half[0] - round), Math.abs(y) - (half[1] - round), Math.abs(z) - (half[2] - round)];
      return Math.hypot(Math.max(d[0]!, 0), Math.max(d[1]!, 0), Math.max(d[2]!, 0)) + Math.min(Math.max(d[0]!, d[1]!, d[2]!), 0) - round;
    },
    lo: [-half[0], -half[1], -half[2]],
    hi: [...half],
    radius: Math.hypot(...half),
    skin: boxSkin(half, 4),
  };
}

/** A box's surface (half-extents `half`), each face cut into k x k quads, outward winding. */
export function boxSkin(half: Vec3, k: number): { positions: Float64Array; indices: Uint32Array } {
  const pos: number[] = [], idx: number[] = [];
  for (let axis = 0; axis < 3; axis++)
    for (const sign of [-1, 1]) {
      const u = (axis + 1) % 3, v = (axis + 2) % 3, base = pos.length / 3;
      for (let j = 0; j <= k; j++)
        for (let i = 0; i <= k; i++) {
          const p: Vec3 = [0, 0, 0];
          p[axis] = sign * half[axis]!;
          p[u] = half[u]! * (2 * i / k - 1);
          p[v] = half[v]! * (2 * j / k - 1);
          pos.push(...p);
        }
      for (let j = 0; j < k; j++)
        for (let i = 0; i < k; i++) {
          const a = base + j * (k + 1) + i, b = a + 1, c = a + k + 1, d = c + 1;
          // (u x v = +axis: counter-clockwise seen from outside on the + face; flipped on the - face)
          if (sign > 0) idx.push(a, b, d, a, d, c);
          else idx.push(a, d, b, a, c, d);
        }
    }
  return { positions: Float64Array.from(pos), indices: Uint32Array.from(idx) };
}

/** A box body: `density` kg/m^3 in water of `waterDensity`. */
export function boxBody(name: string, half: Vec3, density: number, position: Vec3, o: { rotation?: Quat; velocity?: Vec3; waterDensity?: number; round?: number } = {}): BodySpec {
  const water = o.waterDensity ?? 1000;
  const volume = 8 * half[0] * half[1] * half[2];
  return {
    name,
    shape: boxBodyShape(half, o.round ?? 0),
    rigid: boxShape(half[0], half[1], half[2]),
    density,
    waterDensity: water,
    displaced: volume * Math.min(density / water, 1),
    position,
    ...(o.rotation ? { rotation: o.rotation } : {}),
    ...(o.velocity ? { velocity: o.velocity } : {}),
  };
}

/** A vessel (rigid/vessel.ts) floating at its design draft on a surface at `level`, its bow towards
 * `heading` (radians from +x towards +z), its centre at (x, z). */
export function vesselBody(name: string, vessel: Vessel, at: [number, number], level: number, heading = 0): BodySpec {
  const key = `bodyVessel_${name.replace(/\W/g, "")}`;
  const h = -heading / 2;
  return {
    name,
    shape: {
      key,
      wgsl: vessel.wgsl(key),
      sdf: (x, y, z) => vessel.sdf(x, y, z),
      lo: [vessel.lo[0] - vessel.cg[0], vessel.lo[1] - vessel.cg[1], vessel.lo[2] - vessel.cg[2]],
      hi: [vessel.hi[0] - vessel.cg[0], vessel.hi[1] - vessel.cg[1], vessel.hi[2] - vessel.cg[2]],
      radius: vessel.shape().radius + 0.5,
    },
    rigid: vessel.shape(),
    density: vessel.density,
    waterDensity: vessel.spec.waterDensity,
    displaced: vessel.displacement,
    position: [at[0], level - vessel.spec.draft + vessel.cg[1], at[1]],
    rotation: [0, Math.sin(h), 0, Math.cos(h)],
    vessel,
  };
}

/** The WGSL the kernels see (ShaderConfig.bodies): each shape's function, then
 * `bodiesSdf(p)` (the nearest body's signed distance), `bodyNearest(p)` (its index and distance) and
 * `bodyVelocityAt(p)` (that body's velocity at p; zero more than two cells from every body). */
export function bodiesWgsl(specs: readonly BodySpec[]): string {
  const shapes = [...new Map(specs.map((s) => [s.shape.key, s.shape.wgsl])).values()];
  const n = specs.length;
  return /* wgsl */ `
${shapes.join("\n")}
const BODY_COUNT: u32 = ${n}u;
fn bodyRotInv(q: vec4f, v: vec3f) -> vec3f {
  let u = -q.xyz;
  let t = 2.0 * cross(u, v);
  return v + q.w * t + cross(u, t);
}
// Body i's signed distance at p (world): its bounding sphere's when that is clear by two cells (a
// bound, never more than the true distance), else its shape's in its frame.
${specs
  .map(
    (s, i) => `fn bodySdf${i}(p: vec3f) -> f32 {
  let c = params.bodies[${BODY_VEC4 * i}u];
  let far = length(p - c.xyz) - c.w;
  if (far > 2.0 * params.dx) { return far; }
  return ${s.shape.key}(bodyRotInv(params.bodies[${BODY_VEC4 * i + 1}u], p - c.xyz));
}`,
  )
  .join("\n")}
fn bodySdfOf(i: u32, p: vec3f) -> f32 {
  switch (i) {
${specs.map((_, i) => `    case ${i}u: { return bodySdf${i}(p); }`).join("\n")}
    default: { return 1e9; }
  }
}
// The nearest body: (index, distance).
fn bodyNearest(p: vec3f) -> vec2f {
  var best = vec2f(0.0, 1e9);
${specs.map((_, i) => `  { let d = bodySdf${i}(p); if (d < best.y) { best = vec2f(${i}.0, d); } }`).join("\n")}
  return best;
}
fn bodiesSdf(p: vec3f) -> f32 { return bodyNearest(p).y; }
fn bodyVelocityOf(i: u32, p: vec3f) -> vec3f {
  let c = params.bodies[${BODY_VEC4}u * i].xyz;
  return params.bodies[${BODY_VEC4}u * i + 2u].xyz + cross(params.bodies[${BODY_VEC4}u * i + 3u].xyz, p - c);
}
fn bodyVelocityAt(p: vec3f) -> vec3f {
  let b = bodyNearest(p);
  if (b.y > 2.0 * params.dx) { return vec3f(0.0); }
  return bodyVelocityOf(u32(b.x), p);
}`;
}

/** Recompute the apertures over body `index`'s region (Params.bodies[.. + 4, 5]): every face whose
 * cells lie in it. One invocation per face slot of the region's (dims + 1)^3 x 3. */
function regionAperturesSource(prelude: string, index: number): string {
  return `${prelude}
@group(0) @binding(1) var<storage, read_write> apertures: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let id = gid.x + gid.y * nwg.x * 64u;
  let o = vec3i(params.bodies[${BODY_VEC4 * index + 4}u].xyz);
  let n = vec3u(params.bodies[${BODY_VEC4 * index + 5}u].xyz) + vec3u(1u);
  let slots = n.x * n.y * n.z;
  if (id >= 3u * slots) { return; }
  let axis = id / slots;
  let k = id % slots;
  let fc = o + vec3i(i32(k % n.x), i32((k / n.x) % n.y), i32(k / (n.x * n.y)));
  if (!faceInRange(axis, fc)) { return; }
  apertures[faceIndex(axis, fc)] = faceAperture(axis, fc);
}
`;
}

/** Force and torque on body `index` (kinematic: per unit water density), summed per workgroup of the
 * region's cells into `partials` (8 floats a workgroup: force, torque, -, -). */
function forcePartialsSource(prelude: string, index: number, wg: number): string {
  return `${prelude}
@group(0) @binding(1) var<storage, read> apertures: array<f32>;
@group(0) @binding(2) var<storage, read> cellType: array<u32>;
@group(0) @binding(3) var<storage, read> pressure: array<f32>;
@group(0) @binding(4) var<storage, read_write> partials: array<f32>;
var<workgroup> sF: array<vec3f, ${wg}>;
var<workgroup> sT: array<vec3f, ${wg}>;
@compute @workgroup_size(${wg})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3u) {
  let id = gid.x + gid.y * nwg.x * ${wg}u;
  let o = vec3i(params.bodies[${BODY_VEC4 * index + 4}u].xyz);
  let n = vec3u(params.bodies[${BODY_VEC4 * index + 5}u].xyz);
  let centre = params.bodies[${BODY_VEC4 * index}u].xyz;
  var F = vec3f(0.0);
  var T = vec3f(0.0);
  if (id < n.x * n.y * n.z) {
    let c = o + vec3i(i32(id % n.x), i32((id / n.x) % n.y), i32(id / (n.x * n.y)));
    if (cellInRange(c) && (cellType[cellIndex(c)] & 1u) != 0u) {
      let p = pressure[cellIndex(c)];
      let area = params.dx * params.dx;
      for (var k = 0u; k < 6u; k = k + 1u) {
        let axis = k / 2u;
        var fc = c;
        if ((k & 1u) == 1u) { fc[axis] = fc[axis] + 1; }
        if (isWallFace(axis, fc)) { continue; }
        let closed = 1.0 - apertures[faceIndex(axis, fc)];
        if (closed <= 0.0) { continue; }
        var x = cellCenter(c);
        x[axis] = f32(fc[axis]) * params.dx;
        // this body's, not another's or a static solid's
        let near = bodyNearest(x);
        if (u32(near.x) != ${index}u || near.y > staticSdf(x) || near.y > 1.5 * params.dx) { continue; }
        var e = vec3f(0.0);
        e[axis] = select(-1.0, 1.0, (k & 1u) == 1u);
        let dF = p * closed * area * e;
        F = F + dF;
        T = T + cross(x - centre, dF);
      }
    }
  }
  sF[li] = F;
  sT[li] = T;
  workgroupBarrier();
  for (var s = ${wg / 2}u; s > 0u; s = s >> 1u) {
    if (li < s) {
      sF[li] = sF[li] + sF[li + s];
      sT[li] = sT[li] + sT[li + s];
    }
    workgroupBarrier();
  }
  if (li == 0u) {
    let w = 8u * (wid.x + wid.y * nwg.x);
    partials[w] = sF[0].x; partials[w + 1u] = sF[0].y; partials[w + 2u] = sF[0].z;
    partials[w + 3u] = sT[0].x; partials[w + 4u] = sT[0].y; partials[w + 5u] = sT[0].z;
  }
}
`;
}

/** The partials summed into forces[8 index ..]: one workgroup. */
function forceTotalSource(prelude: string, index: number, wg: number, partialsWg: number): string {
  return `${prelude}
@group(0) @binding(1) var<storage, read> partials: array<f32>;
@group(0) @binding(2) var<storage, read_write> forces: array<f32>;
var<workgroup> sF: array<vec3f, ${wg}>;
var<workgroup> sT: array<vec3f, ${wg}>;
@compute @workgroup_size(${wg})
fn main(@builtin(local_invocation_index) li: u32) {
  let n = vec3u(params.bodies[${BODY_VEC4 * index + 5}u].xyz);
  let count = (n.x * n.y * n.z + ${partialsWg - 1}u) / ${partialsWg}u;
  var F = vec3f(0.0);
  var T = vec3f(0.0);
  for (var i = li; i < count; i = i + ${wg}u) {
    F = F + vec3f(partials[8u * i], partials[8u * i + 1u], partials[8u * i + 2u]);
    T = T + vec3f(partials[8u * i + 3u], partials[8u * i + 4u], partials[8u * i + 5u]);
  }
  sF[li] = F;
  sT[li] = T;
  workgroupBarrier();
  for (var s = ${wg / 2}u; s > 0u; s = s >> 1u) {
    if (li < s) {
      sF[li] = sF[li] + sF[li + s];
      sT[li] = sT[li] + sT[li + s];
    }
    workgroupBarrier();
  }
  if (li == 0u) {
    let o = ${8 * index}u;
    forces[o] = sF[0].x; forces[o + 1u] = sF[0].y; forces[o + 2u] = sF[0].z;
    forces[o + 3u] = sT[0].x; forces[o + 4u] = sT[0].y; forces[o + 5u] = sT[0].z;
  }
}
`;
}

/** Floats before a "drag" body's columns in its surface block: its region's origin and size (cells). */
const SURFACE_HEAD = 8;
/** A column with no liquid in it (the region's floor stands for its height), liquid, or under the body itself. */
const DRY = 0, WET = 1, COVERED = 2, COVERED_DRY = 3;

/** A "drag" body's surface block: per column of its region (x, z), from the top down, the first of -- this
 * body (the column is under it: COVERED), liquid (WET: the surface over that cell from its pressure, p / g above
 * it, within the cell, and the grid's velocity there), a static solid (DRY). */
function surfaceSource(prelude: string, index: number, at: number, maxCols: number): string {
  return `${prelude}
@group(0) @binding(1) var<storage, read> cellType: array<u32>;
@group(0) @binding(2) var<storage, read> gridVel: array<f32>;
@group(0) @binding(3) var<storage, read> pressure: array<f32>;
@group(0) @binding(4) var<storage, read_write> forces: array<f32>;
${SAMPLE_WGSL}
// Where to read the water's velocity for liquid at x: clear of the body. Within a couple of cells the grid moves
// with the body (its faces carry the body's velocity), so the drag there read partly the body's own motion -- the
// closer, the finer the grid (a light box breaching at 96 cells/m overshot 1.9 cm, 0.4 cm read clear). Pushed out
// along the body's distance gradient to 2.5 cells; if that lands out of the liquid (air, a static solid, another
// body), the nearest wet point back towards x.
fn wetAt(q: vec3f) -> bool {
  let c = vec3i(floor(q / params.dx));
  return cellInRange(c) && (cellType[cellIndex(c)] & 2u) != 0u && staticSdf(q) >= 0.0 && bodySdfOf(${index}u, q) >= 0.0;
}
fn clearOfBody(x: vec3f) -> vec3f {
  let reach = 2.5 * params.dx;
  let d = bodySdfOf(${index}u, x);
  if (d >= reach) { return x; }
  let e = 0.5 * params.dx;
  let n = vec3f(
    bodySdfOf(${index}u, x + vec3f(e, 0.0, 0.0)) - bodySdfOf(${index}u, x - vec3f(e, 0.0, 0.0)),
    bodySdfOf(${index}u, x + vec3f(0.0, e, 0.0)) - bodySdfOf(${index}u, x - vec3f(0.0, e, 0.0)),
    bodySdfOf(${index}u, x + vec3f(0.0, 0.0, e)) - bodySdfOf(${index}u, x - vec3f(0.0, 0.0, e)));
  let l = length(n);
  if (l < 1e-9) { return x; }
  let out = (n / l) * (reach - max(d, 0.0));
  for (var k = 0; k < 4; k = k + 1) {
    let q = x + out * (1.0 - f32(k) / 4.0);
    if (wetAt(q)) { return q; }
  }
  return x;
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let id = gid.x + gid.y * nwg.x * 64u;
  let o = vec3i(params.bodies[${BODY_VEC4 * index + 4}u].xyz);
  let n = vec3u(params.bodies[${BODY_VEC4 * index + 5}u].xyz);
  if (id == 0u) {
    forces[${at}u] = f32(o.x); forces[${at + 1}u] = f32(o.y); forces[${at + 2}u] = f32(o.z);
    forces[${at + 3}u] = f32(n.x); forces[${at + 4}u] = f32(n.y); forces[${at + 5}u] = f32(n.z);
  }
  if (id >= n.x * n.z || id >= ${maxCols}u) { return; }
  let ix = i32(id % n.x);
  let iz = i32(id / n.x);
  let g = max(length(params.gravity), 1e-6);
  var h = f32(o.y) * params.dx;
  var flag = ${DRY}.0;
  var vel = vec3f(0.0);
  // The surface is the top of water that stands on something: liquid down to a static solid or the region's floor.
  // Liquid that runs down into this body is water on its lid (lifted with it: read as the surface it buoyed the
  // body as if still under, and a breaching body rose on its own lid water for good); liquid over air is a sheet of
  // spray. Neither is the surface: the lid's columns are COVERED (their neighbours' surface), a sheet is passed over.
  var cand = false;
  var ch = 0.0;
  var cv = vec3f(0.0);
  var j = i32(n.y) - 1;
  loop {
    if (j < 0) { if (cand) { h = ch; vel = cv; flag = ${WET}.0; } break; }
    let c = o + vec3i(ix, j, iz);
    j = j - 1;
    if (!cellInRange(c)) { continue; }
    let x = cellCenter(c);
    if (bodySdfOf(${index}u, x) < 0.0) {
      // Under the body: its neighbours' surface (the pressure gets under it) and flow -- if there is water under it.
      // On the floor or over air no flow rises into its bottom (COVERED_DRY: the neighbours' head and flow, none of it
      // upward). (The
      // neighbours' flow, a run-up sheet's straight up beside a body resting on the ground, struck its bottom as if
      // the sheet rose under it and carried it up the wall.)
      flag = ${COVERED_DRY}.0;
      var jj = j;
      loop {
        if (jj < 0) { break; }
        let cu = o + vec3i(ix, jj, iz);
        jj = jj - 1;
        if (!cellInRange(cu)) { continue; }
        let xu = cellCenter(cu);
        if (staticSdf(xu) < 0.0) { break; }
        if (bodySdfOf(${index}u, xu) < 1.5 * params.dx) { continue; }
        if ((cellType[cellIndex(cu)] & 2u) != 0u) { flag = ${COVERED}.0; }
        break;
      }
      break;
    }
    if ((cellType[cellIndex(c)] & 2u) != 0u) {
      if (!cand) {
        // (within the cell: a body under water to the region's top takes the same buoyancy from a surface there --
        // a depth added to all of a closed skin cancels -- and an impact's pressure or a region held at the grid's
        // top by a body thrown out of it never lifts the surface past the water that is there)
        ch = clamp(x.y + pressure[cellIndex(c)] / g, x.y - 0.5 * params.dx, x.y + 0.5 * params.dx);
        cv = sampleVelocity(clearOfBody(x), 0u);
        cand = true;
      }
      continue;
    }
    if (staticSdf(x) < 0.0) { if (cand) { h = ch; vel = cv; flag = ${WET}.0; } break; }
    cand = false;
  }
  // The water's head over the body's height, from the pressure there: standing water gives the surface found above at
  // every level (hydrostatic); in a sheet running past the body the pressure is next to nothing (free on both sides) a
  // little above its foot. A run-up jet up a wall stands on the ground, and its top taken for the surface buoyed and
  // dragged a car or a container up it as if under water to there (tens of meters at full scale). The least head from
  // the body's bottom up: an impact's overpressure (the jet's foot, a plunging crest) never lifts it either.
  if (flag == ${WET}.0) {
    let jb = i32(floor(params.bodies[${BODY_VEC4 * index + 2}u].w / params.dx));
    for (var jj = jb; f32(jj) * params.dx < h; jj = jj + 1) {
      let cb = vec3i(o.x + ix, jj, o.z + iz);
      if (!cellInRange(cb) || staticSdf(cellCenter(cb)) < 0.0) { continue; }
      let xb = cellCenter(cb);
      // (air: the water there is under it)
      if ((cellType[cellIndex(cb)] & 2u) == 0u) { if (xb.y - 0.5 * params.dx < h) { h = max(xb.y - 0.5 * params.dx, f32(o.y) * params.dx); vel = sampleVelocity(clearOfBody(xb - vec3f(0.0, params.dx, 0.0)), 0u); } break; }
      let hb = max(xb.y + pressure[cellIndex(cb)] / g, xb.y - 0.5 * params.dx);
      if (hb < h) { h = hb; vel = sampleVelocity(clearOfBody(xb), 0u); }
    }
  }
  let w = ${at + SURFACE_HEAD}u + 5u * id;
  forces[w] = h; forces[w + 1u] = flag; forces[w + 2u] = vel.x; forces[w + 3u] = vel.y; forces[w + 4u] = vel.z;
}
`;
}

const PARTIAL_WG = 256;
const TOTAL_WG = 256;
/** Cells of pad round a body's box in its region (its motion within a step is well under a cell at the
 * CFL the solver keeps; the aperture stencil reaches a node past each face). */
const REGION_PAD = 2;

const _a = new Float64Array(3), _b = new Float64Array(3);

/** BodySpec.limits on a body after a rigid step of h: whether a cap clamped it. */
function limit(b: Body, l: NonNullable<BodySpec["limits"]>, h: number): boolean {
  if (l.spinDamping) { const k = Math.exp(-l.spinDamping * h); for (let a = 0; a < 3; a++) b.w[a] = b.w[a]! * k; }
  const cap = (v: Float64Array, max: number | undefined) => {
    if (max === undefined) return false;
    const m = Math.hypot(v[0]!, v[1]!, v[2]!);
    if (m <= max) return false;
    for (let a = 0; a < 3; a++) v[a] = (v[a]! * max) / m;
    return true;
  };
  const a = cap(b.v, l.speed);
  return cap(b.w, l.spin) || a;
}

/** One body's CPU side. */
interface Coupled {
  spec: BodySpec;
  body: Body;
  /** Its true mass and inertia, and the artificial added mass and inertia (kg, kg m^2, body frame). */
  mass: number;
  inertia: Vec3;
  ma: number;
  ia: Vec3;
  /** Last step's velocity and spin (for the accelerations the added mass carries over). */
  vPrev: Float64Array;
  wPrev: Float64Array;
  aPrev: Float64Array;
  alphaPrev: Float64Array;
  /** The water's force and torque on it (N, N m about the centre of mass; world), as last read. */
  force: Float64Array;
  torque: Float64Array;
  /** The helm's thrust last step (N). */
  thrust: number;
  /** Its region (cells): this step's and last step's boxes. */
  region: { o: Vec3; n: Vec3 };
  box: { lo: Vec3; hi: Vec3 } | null;
  maxCells: number;
  partials: GPUBuffer | null;
  apertures: BoundKernel;
  /** "pressure": the force's two passes. */
  partialsKernel: BoundKernel | null;
  totalKernel: BoundKernel | null;
  /** "drag": the surface pass, its block in the forces buffer (floats), its column capacity, the hull model and
   * the surface it last read (null until a read lands). */
  surfaceKernel: BoundKernel | null;
  surfaceAt: number;
  maxCols: number;
  hull: FloatingHull | null;
  surface: HeightGrid | null;
}

/** BodyCoupling.saveState's record. */
export interface BodyState {
  bodies: {
    p: number[]; q: number[]; v: number[]; w: number[]; vPrevBody: number[]; asleep: boolean; stillFor: number;
    vPrev: number[]; wPrev: number[]; aPrev: number[]; alphaPrev: number[]; force: number[]; torque: number[];
    thrust: number; surfaceAt: number;
  }[];
  limitHits: number;
  limitSteps: number;
}

/** The bodies' GPU passes and CPU rigid step (see the file comment). */
export class BodyCoupling {
  readonly world: RigidWorld;
  private readonly coupled: Coupled[];
  /** forces[8 i ..]: body i's force (3), torque (3), kinematic; then the "drag" bodies' surface blocks. */
  readonly forces: GPUBuffer;
  private readonly forceFloats: number;
  private readonly dx: number;
  /** Body-steps the limits (BodySpec.limits) clamped a speed or a spin, and body-steps in all. */
  limitHits = 0;
  limitSteps = 0;
  /** The longest step the rigid world takes (s): a fluid step longer than this is split into equal substeps under
   * the same water force. Bodies resting on each other or on the set need it: a contact's correction lands in
   * the next step's added-mass term (m_a a_prev), and at the fluid's step that feeds back and throws stacks
   * apart. Infinity (the default): one rigid step per fluid step. */
  maxRigidStep = Infinity;

  constructor(
    device: GPUDevice,
    private readonly pc: PipelineCache,
    readonly specs: readonly BodySpec[],
    private readonly grid: GridLayout,
    gravity: number,
    prelude: string,
    buffers: { params: GPUBuffer; apertures: GPUBuffer; cellType: GPUBuffer; pressure: GPUBuffer; velocity?: GPUBuffer },
    _cfg: ShaderConfig,
  ) {
    this.dx = grid.dx;
    this.world = new RigidWorld({ gravity: [0, -gravity, 0], sleepSpeed: 0, iterations: 4 });
    // The tank's floor and walls (a sunk body lands on the floor).
    const L = [grid.nx * grid.dx, grid.ny * grid.dx, grid.nz * grid.dx];
    this.world.statics.push(
      staticPlane([0, 1, 0], [0, 0, 0]),
      staticPlane([1, 0, 0], [0, 0, 0]),
      staticPlane([-1, 0, 0], [L[0]!, 0, 0]),
      staticPlane([0, 0, 1], [0, 0, 0]),
      staticPlane([0, 0, -1], [0, 0, L[2]!]),
    );
    // forces: 8 floats a body, then each "drag" body's surface block (SURFACE_HEAD + 5 a column of its region)
    const sideOf = (spec: BodySpec) => Math.ceil((2 * spec.shape.radius) / grid.dx) + 2 * REGION_PAD + 4;
    let floats = Math.max(specs.length, 1) * 8;
    const surfaceAt = specs.map((spec) => {
      if (spec.force !== "drag") return -1;
      if (!spec.shape.skin) throw new Error(`body ${spec.name}: the drag model needs its shape's skin`);
      if (!buffers.velocity) throw new Error(`body ${spec.name}: the drag model needs the grid's velocity`);
      const at = floats;
      floats += SURFACE_HEAD + 5 * sideOf(spec) ** 2;
      return at;
    });
    this.forceFloats = floats;
    this.forces = createStorageBuffer(device, floats * 4, 0, "body forces");
    this.coupled = specs.map((spec, i) => {
      const drag = spec.force === "drag";
      const water = spec.waterDensity;
      const mass = spec.density * spec.rigid.volume;
      const inertia: Vec3 = [spec.density * spec.rigid.inertia[0], spec.density * spec.rigid.inertia[1], spec.density * spec.rigid.inertia[2]];
      const ma = (spec.addedMass ?? (drag ? 0 : 1)) * water * spec.displaced;
      const ia: Vec3 = [inertia[0] * (ma / mass), inertia[1] * (ma / mass), inertia[2] * (ma / mass)];
      // The rigid world steps the body with its inertia raised by the added mass (see the file comment).
      const scaled: Shape = { ...spec.rigid, sdf: spec.rigid.sdf, volume: spec.rigid.volume * (1 + ma / mass), inertia: [spec.rigid.inertia[0] * (1 + ma / mass), spec.rigid.inertia[1] * (1 + ma / mass), spec.rigid.inertia[2] * (1 + ma / mass)] };
      const body = this.world.add({ shape: scaled, density: spec.density, position: [...spec.position], ...(spec.rotation ? { rotation: [...spec.rotation] } : {}), ...(spec.velocity ? { velocity: [...spec.velocity] } : {}), ...(spec.spin ? { spin: [...spec.spin] } : {}) });
      const r = spec.shape.radius;
      const side = Math.ceil((2 * r) / grid.dx) + 2 * REGION_PAD + 4;
      const maxCells = side ** 3;
      const partials = drag ? null : createStorageBuffer(device, Math.ceil(maxCells / PARTIAL_WG) * 32, 0, `body ${spec.name} partials`);
      const k = (key: string, src: string, bufs: GPUBuffer[]) => pc.bind(pc.getPipeline(key, src), [buffers.params, ...bufs], key);
      // A floating body starts held up by what it displaces (the first force read lands after a step).
      const force = new Float64Array([0, drag ? 0 : spec.waterDensity * spec.displaced * gravity, 0]);
      const maxCols = drag ? sideOf(spec) ** 2 : 0;
      // (FloatingHull takes a vessel for its skin, centre of gravity and water: a body's skin is about its centre)
      const hull = drag
        ? new FloatingHull({ skin: () => spec.shape.skin!, cg: [0, 0, 0], spec: { waterDensity: water, length: 0 } } as unknown as Vessel, body, { gravity, cd: spec.drag?.cd, cf: spec.drag?.cf, radiation: spec.drag?.radiation })
        : null;
      const c: Coupled = {
        spec,
        body,
        mass,
        inertia,
        ma,
        ia,
        vPrev: new Float64Array(body.v),
        wPrev: new Float64Array(body.w),
        aPrev: new Float64Array(3),
        alphaPrev: new Float64Array(3),
        force,
        torque: new Float64Array(3),
        thrust: spec.helm?.thrust ?? 0,
        region: { o: [0, 0, 0], n: [1, 1, 1] },
        box: null,
        maxCells,
        partials,
        apertures: k(`body ${i} apertures`, regionAperturesSource(prelude, i), [buffers.apertures]),
        partialsKernel: partials ? k(`body ${i} force partials`, forcePartialsSource(prelude, i, PARTIAL_WG), [buffers.apertures, buffers.cellType, buffers.pressure, partials]) : null,
        totalKernel: partials ? k(`body ${i} force total`, forceTotalSource(prelude, i, TOTAL_WG, PARTIAL_WG), [partials, this.forces]) : null,
        surfaceKernel: drag ? k(`body ${i} surface`, surfaceSource(prelude, i, surfaceAt[i]!, maxCols), [buffers.cellType, buffers.velocity!, buffers.pressure, this.forces]) : null,
        surfaceAt: surfaceAt[i]!,
        maxCols,
        hull,
        surface: null,
      };
      this.updateRegion(c);
      return c;
    });
  }

  get bodies(): Body[] {
    return this.coupled.map((c) => c.body);
  }

  /** The body's true mass (kg) and the water's last force on it (N, world). */
  massOf(i: number): number {
    return this.coupled[i]!.mass;
  }
  forceOn(i: number): { force: Float64Array; torque: Float64Array; thrust: number } {
    const c = this.coupled[i]!;
    return { force: c.force, torque: c.torque, thrust: c.thrust };
  }

  /** The world box the body's solid covers at its pose (from its body-frame box's corners). */
  private worldBox(c: Coupled): { lo: Vec3; hi: Vec3 } {
    const { lo, hi } = c.spec.shape;
    const b = c.body;
    const wlo: Vec3 = [Infinity, Infinity, Infinity], whi: Vec3 = [-Infinity, -Infinity, -Infinity];
    for (let k = 0; k < 8; k++) {
      rotate(b.q, 0, k & 1 ? hi[0] : lo[0], k & 2 ? hi[1] : lo[1], k & 4 ? hi[2] : lo[2], _a);
      for (let a = 0; a < 3; a++) {
        wlo[a] = Math.min(wlo[a]!, _a[a]! + b.p[a]!);
        whi[a] = Math.max(whi[a]!, _a[a]! + b.p[a]!);
      }
    }
    return { lo: wlo, hi: whi };
  }

  /** This step's region: the cells under last step's box and this one's, padded, within the grid. */
  private updateRegion(c: Coupled): void {
    const now = this.worldBox(c);
    const prev = c.box ?? now;
    c.box = now;
    const g = this.grid, dims = [g.nx, g.ny, g.nz];
    const o: Vec3 = [0, 0, 0], n: Vec3 = [1, 1, 1];
    for (let a = 0; a < 3; a++) {
      const lo = Math.max(0, Math.floor(Math.min(now.lo[a]!, prev.lo[a]!) / g.dx) - REGION_PAD);
      const hi = Math.min(dims[a]!, Math.ceil(Math.max(now.hi[a]!, prev.hi[a]!) / g.dx) + REGION_PAD);
      o[a] = lo;
      n[a] = Math.max(hi - lo, 1);
    }
    // (the regions' buffers were sized for the bounding sphere; a box can't outgrow it)
    while (n[0] * n[1] * n[2] > c.maxCells) for (let a = 0; a < 3; a++) n[a] = Math.max(1, n[a]! - 1);
    c.region = { o, n };
  }

  /** The bodies' block of the step's uniforms (BODY_VEC4 vec4s each). */
  pack(): Float32Array<ArrayBuffer> {
    const out = new Float32Array(this.coupled.length * BODY_VEC4 * 4);
    this.coupled.forEach((c, i) => {
      const b = c.body, o = i * BODY_VEC4 * 4;
      out.set([b.p[0]!, b.p[1]!, b.p[2]!, c.spec.shape.radius], o);
      out.set([b.q[0]!, b.q[1]!, b.q[2]!, b.q[3]!], o + 4);
      // (w: the bottom of the body's world box, for the drag model's surface pass)
      out.set([b.v[0]!, b.v[1]!, b.v[2]!, c.box ? c.box.lo[1] : b.p[1]! - c.spec.shape.radius], o + 8);
      out.set([b.w[0]!, b.w[1]!, b.w[2]!, 0], o + 12);
      out.set([...c.region.o, 0], o + 16);
      out.set([...c.region.n, 0], o + 20);
    });
    return out;
  }

  /**
   * The CPU's half of a step: every body moved by dt under gravity and the water's last force (with the
   * added mass's correction and the helm), then each one's region for this step.
   */
  advance(dt: number, gravity: number): void {
    for (const c of this.coupled) {
      const b = c.body, s = c.spec;
      // F + m_a (a_prev - g): the added mass carried over (see the file comment)
      b.force[0] = c.force[0]! + c.ma * c.aPrev[0]!;
      b.force[1] = c.force[1]! + c.ma * (c.aPrev[1]! + gravity);
      b.force[2] = c.force[2]! + c.ma * c.aPrev[2]!;
      // tau + I_a alpha_prev (I_a in the world: R diag R^T)
      rotateInv(b.q, 0, c.alphaPrev[0]!, c.alphaPrev[1]!, c.alphaPrev[2]!, _a);
      rotate(b.q, 0, _a[0]! * c.ia[0], _a[1]! * c.ia[1], _a[2]! * c.ia[2], _b);
      b.torque[0] = c.torque[0]! + _b[0]!;
      b.torque[1] = c.torque[1]! + _b[1]!;
      b.torque[2] = c.torque[2]! + _b[2]!;
      const h = s.helm;
      if (h) {
        rotate(b.q, 0, 1, 0, 0, _a);
        const ax = _a[0]!, ay = _a[1]!, az = _a[2]!;
        rotate(b.q, 0, h.at[0], h.at[1], h.at[2], _b);
        let thrust = h.thrust;
        if (h.hold) {
          const n = Math.hypot(ax, az) || 1;
          const short = ((h.hold.x - b.p[0]!) * ax + (h.hold.z - b.p[2]!) * az) / n;
          const ahead = (b.v[0]! * ax + b.v[2]! * az) / n;
          thrust = Math.min(Math.max(h.thrust + h.hold.gain * short - h.hold.damping * ahead, -h.hold.max), h.hold.max);
          // across: the thrusters, at the centre of gravity (horizontal, square to the heading)
          const sx = -az / n, sz = ax / n;
          const off = (h.hold.x - b.p[0]!) * sx + (h.hold.z - b.p[2]!) * sz;
          const slip = b.v[0]! * sx + b.v[2]! * sz;
          const side = Math.min(Math.max(h.hold.gain * off - h.hold.damping * slip, -h.hold.max / 3), h.hold.max / 3);
          b.force[0] = b.force[0]! + side * sx;
          b.force[2] = b.force[2]! + side * sz;
        }
        c.thrust = thrust;
        b.applyForce(thrust * ax, thrust * ay, thrust * az, b.p[0]! + _b[0]!, b.p[1]! + _b[1]!, b.p[2]! + _b[2]!);
        if (h.heading !== null) {
          let err = h.heading - Math.atan2(az, ax);
          err = Math.atan2(Math.sin(err), Math.cos(err));
          b.torque[1] = b.torque[1]! - h.kp * err - h.kd * b.w[1]!;
        }
      }
      c.vPrev.set(b.v);
      c.wPrev.set(b.w);
    }
    const n = Number.isFinite(this.maxRigidStep) ? Math.max(1, Math.ceil(dt / this.maxRigidStep)) : 1;
    // (each step clears the bodies' force and torque: every substep gets this step's again)
    const held = n > 1 ? this.coupled.map((c) => [Float64Array.from(c.body.force), Float64Array.from(c.body.torque)] as const) : null;
    for (let k = 0; k < n; k++) {
      if (held && k > 0) this.coupled.forEach((c, i) => { c.body.force.set(held[i]![0]); c.body.torque.set(held[i]![1]); });
      // "drag" bodies: the water's force at this substep's pose and velocity, on the surface last read
      for (const c of this.coupled) if (c.hull && c.surface) c.hull.apply(c.surface);
      this.world.step(dt / n);
      for (const c of this.coupled)
        if (c.spec.limits) {
          this.limitSteps++;
          if (limit(c.body, c.spec.limits, dt / n)) this.limitHits++;
        }
    }
    for (const c of this.coupled) {
      const b = c.body;
      for (let a = 0; a < 3; a++) {
        c.aPrev[a] = (b.v[a]! - c.vPrev[a]!) / dt;
        c.alphaPrev[a] = (b.w[a]! - c.wPrev[a]!) / dt;
      }
      this.updateRegion(c);
    }
  }

  /** Each body's region apertures (at the step's start, before anything reads them). */
  encodeApertures(pass: GPUComputePassEncoder): void {
    for (const c of this.coupled) {
      const slots = 3 * (c.region.n[0] + 1) * (c.region.n[1] + 1) * (c.region.n[2] + 1);
      this.pc.runLinear(pass, c.apertures, slots, 64);
    }
  }

  /** The water's force on each body from this step's pressure (after the solve). */
  encodeForces(pass: GPUComputePassEncoder): void {
    for (const c of this.coupled) {
      if (c.surfaceKernel) {
        this.pc.runLinear(pass, c.surfaceKernel, Math.max(1, Math.min(c.region.n[0] * c.region.n[2], c.maxCols)), 64);
        continue;
      }
      this.pc.runLinear(pass, c.partialsKernel!, c.region.n[0] * c.region.n[1] * c.region.n[2], PARTIAL_WG);
      this.pc.run(pass, c.totalKernel!, 1);
    }
  }

  /** The forces buffer's read (with the solver's per-step reads). */
  get forceRead(): { buffer: GPUBuffer; byteLength: number } {
    return { buffer: this.forces, byteLength: this.forceFloats * 4 };
  }

  /** A force read landed: kinematic -> N (the water's density). */
  takeForces(values: Float32Array): void {
    this.coupled.forEach((c, i) => {
      if (c.hull) {
        c.surface = this.surfaceOf(values, c.surfaceAt, c.maxCols, c.surface);
        return;
      }
      const rho = c.spec.waterDensity;
      for (let a = 0; a < 3; a++) {
        const F = values[8 * i + a]!, T = values[8 * i + 3 + a]!;
        if (Number.isFinite(F)) c.force[a] = rho * F;
        if (Number.isFinite(T)) c.torque[a] = rho * T;
      }
    });
  }

  /** A "drag" body's surface block as a HeightGrid over its region's columns (cell centres): the columns under the
   * body take their wet neighbours' heights and velocities (spread a few cells in; nothing upward with no water under
   * the body), dry ones the region's floor. */
  private surfaceOf(values: Float32Array, at: number, maxCols: number, prev: HeightGrid | null): HeightGrid | null {
    const nx = Math.round(values[at + 3]!), nz = Math.round(values[at + 5]!);
    if (!(nx > 0 && nz > 0) || nx * nz > maxCols) return prev;
    const dx = this.dx, floor = values[at + 1]! * dx;
    const grid = prev && prev.nx === nx && prev.nz === nz ? prev : new HeightGrid([0, 0], dx, nx, nz, 0);
    (grid as { origin: [number, number] }).origin = [(values[at]! + 0.5) * dx, (values[at + 2]! + 0.5) * dx];
    const H = grid.heights, V = grid.velocities, flag = new Uint8Array(nx * nz);
    for (let k = 0; k < nx * nz; k++) {
      const w = at + SURFACE_HEAD + 5 * k;
      flag[k] = values[w + 1]!;
      H[k] = flag[k] === WET ? values[w]! : floor;
      V.set(flag[k] === WET ? [values[w + 2]!, values[w + 3]!, values[w + 4]!] : [0, 0, 0], 3 * k);
    }
    const dryUnder = new Uint8Array(nx * nz);
    for (let k = 0; k < nx * nz; k++) if (flag[k] === COVERED_DRY) { dryUnder[k] = 1; flag[k] = COVERED; }
    // the covered columns from their wet (or already filled) neighbours, a ring at a time
    for (let pass = 0; pass < 8; pass++) {
      let left = 0;
      const next = flag.slice();
      for (let j = 0; j < nz; j++)
        for (let i = 0; i < nx; i++) {
          const k = j * nx + i;
          if (flag[k] !== COVERED) continue; // (COVERED_DRY folded into COVERED, below)
          let n = 0, h = 0, v0 = 0, v1 = 0, v2 = 0;
          for (const [di, dj] of [[1, 0], [-1, 0], [0, 1], [0, -1]] as const) {
            const a = i + di, b = j + dj;
            if (a < 0 || b < 0 || a >= nx || b >= nz) continue;
            const q = b * nx + a;
            if (flag[q] !== WET) continue;
            n++; h += H[q]!; v0 += V[3 * q]!; v1 += V[3 * q + 1]!; v2 += V[3 * q + 2]!;
          }
          if (!n) { left++; continue; }
          H[k] = h / n;
          // (no water under the body there: no flow at its bottom, but its sides take their velocity between the outer
          // ring of these columns and the wet ones round it -- zeroing that ring halved the drag of the flow past a
          // resting body, and the tsunami's debris lagged the flood. The ring keeps the flow past it, nothing rising.)
          if (!dryUnder[k]) { V[3 * k] = v0 / n; V[3 * k + 1] = v1 / n; V[3 * k + 2] = v2 / n; }
          else if (pass === 0) { V[3 * k] = v0 / n; V[3 * k + 1] = Math.min(v1 / n, 0); V[3 * k + 2] = v2 / n; }
          next[k] = WET;
        }
      flag.set(next);
      if (!left) break;
    }
    // (still covered: no water round the body)
    for (let k = 0; k < nx * nz; k++) if (flag[k] === COVERED) H[k] = floor;
    return grid;
  }

  /** The bodies' CPU state (each body's pose, velocities and the step's carried terms: last step's velocity
   * and accelerations for the added mass, the water's force as last read, the helm's thrust), as plain
   * numbers -- for a saved run (FlipSolver.saveState) to carry on from. */
  saveState(): BodyState {
    const a = (x: ArrayLike<number>) => Array.from(x);
    return {
      bodies: this.coupled.map((c) => {
        const b = c.body;
        return {
          p: a(b.p), q: a(b.q), v: a(b.v), w: a(b.w), vPrevBody: a(b.vPrev), asleep: b.asleep, stillFor: b.stillFor,
          vPrev: a(c.vPrev), wPrev: a(c.wPrev), aPrev: a(c.aPrev), alphaPrev: a(c.alphaPrev), force: a(c.force), torque: a(c.torque),
          thrust: c.thrust, surfaceAt: c.surfaceAt,
        };
      }),
      limitHits: this.limitHits,
      limitSteps: this.limitSteps,
    };
  }

  /** Puts back what saveState took. The apertures round the bodies are a fresh solver's (the static solids'
   * alone), so each body's last box is forgotten: the next step stamps it where it is. */
  loadState(s: BodyState): void {
    if (s.bodies.length !== this.coupled.length) throw new Error(`saved state has ${s.bodies.length} bodies, this scene ${this.coupled.length}`);
    s.bodies.forEach((sb, i) => {
      const c = this.coupled[i]!, b = c.body;
      b.p.set(sb.p); b.q.set(sb.q); b.v.set(sb.v); b.w.set(sb.w); b.vPrev.set(sb.vPrevBody);
      b.asleep = sb.asleep; b.stillFor = sb.stillFor;
      c.vPrev.set(sb.vPrev); c.wPrev.set(sb.wPrev); c.aPrev.set(sb.aPrev); c.alphaPrev.set(sb.alphaPrev);
      c.force.set(sb.force); c.torque.set(sb.torque);
      c.thrust = sb.thrust; c.surfaceAt = sb.surfaceAt;
      c.box = null;
      this.updateRegion(c);
    });
    this.limitHits = s.limitHits;
    this.limitSteps = s.limitSteps;
  }

  /** Bodies follow a roaming tank's shift (their positions are the tank's). */
  shift(dx: number, dz: number): void {
    for (const c of this.coupled) {
      c.body.p[0] = c.body.p[0]! - dx;
      c.body.p[2] = c.body.p[2]! - dz;
      c.box = null;
      this.updateRegion(c);
    }
  }

  destroy(): void {
    this.forces.destroy();
    for (const c of this.coupled) c.partials?.destroy();
    this.world.dispose();
  }
}
