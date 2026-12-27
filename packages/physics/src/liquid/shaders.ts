import { NEAR_VIRTUAL_WGSL, VIRTUAL_EXCESS_WGSL } from "./narrowband-wgsl.js";
import { HASH_WGSL } from "webgpu-compute-kit";
import { SIM_PARAMS } from "./params.js";
import { FRACTION_INSIDE_WGSL } from "./solids.js";
import { NO_SEA_RELAX_WGSL } from "./sea.js";
import type { UniFluidsConfig } from "./unifluids.js";

/** Smallest aperture of a face that is open at all: a sliver of a face would barely couple
 * its cells in the pressure solve, which slows its convergence for no visible gain. */
const MIN_APERTURE = 0.05;

/** Cells round a moving body the narrow band keeps particles in (nearBody): the body only ever moves
 * into particle-carried water, never into the grid-carried interior. */
export const BODY_BAND = 3;

/** Scene solids from the signed distance field (solids.ts): face apertures from the field at
 * each face's four corners, solid cells where all eight corners are inside -- so a cell is
 * solid exactly when its six faces are closed, and no pressure unknown is left without an
 * open face. Everything outside the tank is solid. */
function solidPredicatesWgsl(sdfWgsl: string | undefined, bodies: ShaderConfig["bodies"]): string {
  // With moving bodies the scene's field is the static solids' (staticSdf) and the bodies'.
  const statics = sdfWgsl ? sdfWgsl.replace(/fn sceneSdf\(/, "fn staticSdf(") : "fn staticSdf(p: vec3f) -> f32 { return 1e9; }";
  const field = bodies
    ? `${statics}
${bodies.wgsl}
fn sceneSdf(p: vec3f) -> f32 { return min(staticSdf(p), bodiesSdf(p)); }
// The solids' velocity at p: a body's where it is the solid there, else 0 (the static solids and the tank are at
// rest -- a face of the quay or the ground beside a body is not the body's: given its velocity, it pumped water).
fn solidVelocityAt(p: vec3f) -> vec3f {
  let b = bodyNearest(p);
  if (b.y > 2.0 * params.dx || staticSdf(p) <= b.y) { return vec3f(0.0); }
  return bodyVelocityOf(u32(b.x), p);
}
// Within BODY_BAND cells of a body: the narrow band keeps particles there (narrowband.ts).
fn nearBody(p: vec3f) -> bool { return bodiesSdf(p) < ${BODY_BAND}.0 * params.dx; }`
    : `${sdfWgsl}
fn staticSdf(p: vec3f) -> f32 { return sceneSdf(p); }
fn solidVelocityAt(p: vec3f) -> vec3f { return vec3f(0.0); }
fn nearBody(p: vec3f) -> bool { return false; }`;
  return /* wgsl */ `${field}
${FRACTION_INSIDE_WGSL}
fn sceneSolid(p: vec3f) -> bool { return sceneSdf(p) < 0.0; }
fn nodeSdf(n: vec3i) -> f32 { return sceneSdf(vec3f(n) * params.dx); }

fn isSolidCell(c: vec3i) -> bool {
  if (!cellInRange(c)) { return true; }
  for (var k = 0u; k < 8u; k = k + 1u) {
    if (nodeSdf(c + vec3i(i32(k & 1u), i32((k >> 1u) & 1u), i32(k >> 2u))) >= 0.0) { return false; }
  }
  return true;
}

// The fraction of face (axis, c) open to liquid: 0 on the tank walls and inside solids.
fn faceAperture(axis: u32, c: vec3i) -> f32 {
  if (isWallFace(axis, c)) { return 0.0; }
  let u = (axis + 1u) % 3u;
  let v = (axis + 2u) % 3u;
  var du = vec3i(0);
  du[u] = 1;
  var dv = vec3i(0);
  dv[v] = 1;
  let corners = vec4f(nodeSdf(c), nodeSdf(c + du), nodeSdf(c + du + dv), nodeSdf(c + dv));
  // Closed exactly when all four corners are inside -- the same test as isSolidCell's, so a
  // cell is solid exactly when its faces are all closed. (Not from the fraction: with one
  // corner barely outside, 1 - fractionInside rounds to 0, and a cell left open with every
  // face closed is a pressure unknown with no equation -- the solve blows up.)
  if (all(corners < vec4f(0.0))) { return 0.0; }
  return max(1.0 - fractionInside(corners), ${MIN_APERTURE});
}

fn isSolidFace(axis: u32, c: vec3i) -> bool {
  return faceAperture(axis, c) == 0.0;
}

// Outward normal of the solids at p (the field's gradient).
fn solidNormal(p: vec3f) -> vec3f {
  let e = 0.25 * params.dx;
  let g = vec3f(
    sceneSdf(p + vec3f(e, 0.0, 0.0)) - sceneSdf(p - vec3f(e, 0.0, 0.0)),
    sceneSdf(p + vec3f(0.0, e, 0.0)) - sceneSdf(p - vec3f(0.0, e, 0.0)),
    sceneSdf(p + vec3f(0.0, 0.0, e)) - sceneSdf(p - vec3f(0.0, 0.0, e)),
  );
  return select(vec3f(0.0, 1.0, 0.0), normalize(g), dot(g, g) > 1e-20);
}`;
}

/** Only the tank walls: every interior face fully open. */
const NO_SOLIDS_WGSL = /* wgsl */ `
fn sceneSdf(p: vec3f) -> f32 { return 1e9; }
fn staticSdf(p: vec3f) -> f32 { return 1e9; }
fn solidVelocityAt(p: vec3f) -> vec3f { return vec3f(0.0); }
fn nearBody(p: vec3f) -> bool { return false; }
fn sceneSolid(p: vec3f) -> bool { return false; }
fn isSolidCell(c: vec3i) -> bool { return !cellInRange(c); }
fn faceAperture(axis: u32, c: vec3i) -> f32 { return select(1.0, 0.0, isWallFace(axis, c)); }
fn isSolidFace(axis: u32, c: vec3i) -> bool { return isWallFace(axis, c); }
fn solidNormal(p: vec3f) -> vec3f { return vec3f(0.0, 1.0, 0.0); }`;

/** All simulation kernels, as WGSL generated from one shared prelude. Each is a separate
 * module (not one module with many entry points) because `layout: "auto"` only includes
 * the bindings an entry point actually uses -- separate modules keep every kernel's
 * binding list explicit and sequential, which is what PipelineCache.bind expects. */

export const WG = 64;

/** Fixed-point scale of the P2G accumulators (mass and momentum per face, as i32). Native
 * integer atomicAdd is several times cheaper than a float compare-exchange loop under
 * contention, and integer sums are order-independent, so P2G is deterministic. 2^20 leaves
 * |sum| < 2048 per face: a face's mass is ~8 (one cell's particles) and momentum ~8 v, so
 * speeds up to ~250 m/s fit, at a resolution of 1e-6 per deposit. */
export const ACCUM_SCALE = 1 << 20;

/** What varies per scene in the generated WGSL. */
export interface ShaderConfig {
  /** WGSL defining `fn sceneSdf(p: vec3f) -> f32`, the signed distance to the scene's solids
   * (solids.ts solidField). Omitted: only the tank walls are solid. */
  solidWgsl?: string;
  /** WGSL defining `fn sceneSink(p: vec3f) -> bool`: a drain. Particles that advect into it
   * are deleted (marked dead, as the narrow band does), which leaves its cells empty -- air
   * at p = 0 -- so the liquid above flows out through it. Two fluids: its cells are outside
   * air (the air's hydrostatic pressure, as past an open side). Omitted: no drain. */
  sinkWgsl?: string;
  /** Air is simulated (grid velocity, density params.airDensity) instead of being empty
   * space at p = 0: the whole non-solid domain becomes pressure unknowns. */
  twoPhase: boolean;
  /** Narrow-band FLIP (narrowband.ts): the volume correction leaves cells near the
   * grid-carried virtual region alone. Free-surface scenes only. */
  narrowBand?: boolean;
  /** Open sides of the tank (openSides): bit a for the low side of axis a, bit 3 + a for the
   * high side. Liquid flows out through them into air at p = 0, and particles that leave are
   * gone. Free surface, or two fluids (past it: the air's hydrostatic pressure). */
  open?: number;
  /** WGSL `fn seaRelax(p: vec3f, v: vec3f, wake: vec4f) -> vec3f` (sea.ts): wave generation. Omitted: none. */
  seaWgsl?: string;
  /** WGSL `fn seaDepartureAt(xz: vec2f) -> vec4f` (sea.ts seaDepartureWgsl), for G2P only.
   * Omitted: none. */
  seaDepartureWgsl?: string;
  /** The sides the open sea lies beyond (sea.ts seaSides). */
  seaSides?: number;
  /** Two-phase scenes: air and water as two fluids coupled by drag (unifluids.ts), rather
   * than one density-weighted mixture velocity. airBand > 0: only the air near the water is
   * simulated (pressure unknowns); the rest is still air at its hydrostatic pressure. */
  uniFluids?: UniFluidsConfig;
  /** Moving rigid bodies (bodies.ts): their count (Params.bodies holds BODY_VEC4 vec4s each) and
   * their WGSL (bodiesWgsl: `bodiesSdf`, `bodyNearest`, `bodyVelocityAt`). Omitted: none. */
  bodies?: { count: number; wgsl: string };
  /** Scene.speedLimit: G2P caps each particle's speed at this (m/s). Omitted: no cap. */
  speedLimit?: number;
}

/** ShaderConfig.open from a scene's open sides. */
export function openSides(open: Partial<Record<"x0" | "x1" | "y1" | "z0" | "z1", boolean>> | undefined): number {
  if (!open) return 0;
  return (open.x0 ? 1 : 0) | (open.z0 ? 4 : 0) | (open.x1 ? 8 : 0) | (open.y1 ? 16 : 0) | (open.z1 ? 32 : 0);
}

export function prelude(cfg: ShaderConfig): string {
  return /* wgsl */ `
${cfg.bodies ? SIM_PARAMS.wgsl("Params").replace(/\}\s*$/, `  bodies: array<vec4f, ${6 * cfg.bodies.count}>,\n}\n`) : SIM_PARAMS.wgsl("Params")}
@group(0) @binding(0) var<uniform> params: Params;

const WG: u32 = ${WG}u;
const ACCUM_SCALE: f32 = ${ACCUM_SCALE}.0;
const INV_ACCUM_SCALE: f32 = ${1 / ACCUM_SCALE};
// Fixed-point accumulator entry -> float (see ACCUM_SCALE).
fn fromAccum(a: i32) -> f32 { return f32(a) * INV_ACCUM_SCALE; }
const POLY6_NORM3: f32 = ${((35 / 32) ** 3).toFixed(9)};

fn linearId(gid: vec3u, nwg: vec3u) -> u32 {
  return gid.x + gid.y * nwg.x * WG;
}

fn poly6(r: f32) -> f32 {
  let s = max(1.0 - r * r, 0.0);
  return s * s * s;
}

// W_T, Eq. 19 -- see stflip.ts temporalKernel.
fn temporalKernel(tau: f32) -> f32 {
  if (tau > 0.5) { return 0.0; }
  return (35.0 / 16.0) * poly6(tau - 0.5);
}

// Faces of component \`axis\` form a grid one larger along \`axis\`.
fn faceDims(axis: u32) -> vec3i {
  var d = vec3i(params.dims);
  d[axis] = d[axis] + 1;
  return d;
}

fn faceOffset(axis: u32) -> u32 {
  if (axis == 0u) { return 0u; }
  if (axis == 1u) { return params.offV; }
  return params.offW;
}

fn faceIndex(axis: u32, c: vec3i) -> u32 {
  let d = faceDims(axis);
  return faceOffset(axis) + u32(c.x + d.x * (c.y + d.y * c.z));
}

fn faceInRange(axis: u32, c: vec3i) -> bool {
  let d = faceDims(axis);
  return all(c >= vec3i(0)) && all(c < d);
}

// Decodes a packed face index into (axis, face coords).
fn faceCoords(f: u32) -> vec4i {
  var axis = 0u;
  var local = f;
  if (f >= params.offW) { axis = 2u; local = f - params.offW; }
  else if (f >= params.offV) { axis = 1u; local = f - params.offV; }
  let d = vec3u(faceDims(axis));
  let x = local % d.x;
  let y = (local / d.x) % d.y;
  let z = local / (d.x * d.y);
  return vec4i(i32(x), i32(y), i32(z), i32(axis));
}

// The tank's open sides (ShaderConfig.open): bit a low, bit 3 + a high.
const OPEN_SIDES: u32 = ${cfg.open ?? 0}u;

// Faces on the tank walls: normal velocity is pinned to zero there (solid, aperture 0). The
// boundary faces of an open side are not walls.
fn isWallFace(axis: u32, c: vec3i) -> bool {
  let lo = c[axis] == 0 && (OPEN_SIDES & (1u << axis)) == 0u;
  let hi = c[axis] == i32(params.dims[axis]) && (OPEN_SIDES & (8u << axis)) == 0u;
  return lo || hi;
}

// A cell outside the tank only past open sides: air, not wall.
fn outsideOpen(c: vec3i) -> bool {
  if (OPEN_SIDES == 0u) { return false; }
  var any = false;
  for (var a = 0u; a < 3u; a = a + 1u) {
    if (c[a] < 0) {
      if ((OPEN_SIDES & (1u << a)) == 0u) { return false; }
      any = true;
    } else if (c[a] >= i32(params.dims[a])) {
      if ((OPEN_SIDES & (8u << a)) == 0u) { return false; }
      any = true;
    }
  }
  return any;
}

// Keeps p inside the tank's closed sides (a margin in); past an open side it may go.
fn clampToTank(p: vec3f, margin: f32) -> vec3f {
  var q = p;
  for (var a = 0u; a < 3u; a = a + 1u) {
    if ((OPEN_SIDES & (1u << a)) == 0u) { q[a] = max(q[a], margin); }
    if ((OPEN_SIDES & (8u << a)) == 0u) { q[a] = min(q[a], params.domain[a] - margin); }
  }
  return q;
}

fn cellInRange(c: vec3i) -> bool {
  return all(c >= vec3i(0)) && all(c < vec3i(params.dims));
}

fn cellIndex(c: vec3i) -> u32 {
  let d = vec3i(params.dims);
  return u32(c.x + d.x * (c.y + d.y * c.z));
}

fn cellCoords(i: u32) -> vec3i {
  let d = params.dims;
  return vec3i(i32(i % d.x), i32((i / d.x) % d.y), i32(i / (d.x * d.y)));
}

// Position -> continuous face-grid coordinates for component \`axis\`: faces of axis a sit at
// integer multiples of dx along a and at cell centers (half-integers) along the others.
fn faceSpace(axis: u32, p: vec3f) -> vec3f {
  var g = p * params.invDx - vec3f(0.5);
  g[axis] = g[axis] + 0.5;
  return g;
}

// Beta_f = alpha_f / rho(phi_f), rho(phi) = rho_l phi + rho_g (1 - phi) (the paper's face
// density, Sec. 3.6) with rho_l = 1 and rho_g = params.airDensity -- 0 in free-surface scenes.
fn faceBeta(phi: f32) -> f32 {
  return 1.0 / max(phi + params.airDensity * (1.0 - phi), params.rhoFloor);
}

// ---- Scene solids (tank walls plus any interior geometry, solids.ts) ----
${cfg.sinkWgsl ?? "fn sceneSink(p: vec3f) -> bool { return false; }"}
${cfg.seaWgsl ?? NO_SEA_RELAX_WGSL}

fn cellCenter(c: vec3i) -> vec3f {
  return (vec3f(c) + vec3f(0.5)) * params.dx;
}
${cfg.solidWgsl || cfg.bodies ? solidPredicatesWgsl(cfg.solidWgsl, cfg.bodies) : NO_SOLIDS_WGSL}

// The solids' velocity normal to face (axis, fc), at its centre (0 but at a moving body).
fn solidFaceVelocity(axis: u32, fc: vec3i) -> f32 {
  if (isWallFace(axis, fc)) { return 0.0; }
  var x = (vec3f(fc) + vec3f(0.5)) * params.dx;
  x[axis] = f32(fc[axis]) * params.dx;
  return solidVelocityAt(x)[axis];
}

fn cellOf(p: vec3f) -> vec3i {
  return vec3i(floor(p * params.invDx));
}

// The pressure in cell c past an open side: the air's hydrostatic, 0 half a cell above the
// top (0 everywhere in free-surface scenes, where airDensity is 0).
fn ghostPressure(c: vec3i) -> f32 {
  let top = vec3f(0.5 * params.domain.x, params.domain.y + 0.5 * params.dx, 0.5 * params.domain.z);
  return params.airDensity * dot(params.gravity, cellCenter(c) - top);
}
`;
}

/** Trilinear sampling of one velocity component from a packed face array, at `base`
 * (0 for the new field, numFaces for the saved pre-projection field). Needs `gridVel`. */
// Trilinear sampling of face values read through `fn fetchVel8(axis: u32, c0: vec3i, base: u32)
// -> array<f32, 8>` (gridVel at base + the 2x2x2 faces from (axis, c0), corner n at offset
// (n & 1, (n >> 1) & 1, n >> 2)), which the kernel defines: SAMPLE_WGSL reads global memory,
// the tiled G2P a tile's staged copy (particle-tiles.ts stagedFacesWgsl).
export const SAMPLE_CORE_WGSL = /* wgsl */ `
fn sampleComponent(axis: u32, p: vec3f, base: u32) -> f32 {
  let d = faceDims(axis);
  let g = clamp(faceSpace(axis, p), vec3f(0.0), vec3f(d - vec3i(1)));
  let c0 = min(vec3i(floor(g)), d - vec3i(2));
  let t = g - vec3f(c0);
  let vel = fetchVel8(axis, c0, base);
  var acc = 0.0;
  for (var n = 0u; n < 8u; n = n + 1u) {
    let o = vec3i(i32(n & 1u), i32((n >> 1u) & 1u), i32((n >> 2u) & 1u));
    let w = mix(1.0 - t, t, vec3f(o));
    acc = acc + w.x * w.y * w.z * vel[n];
  }
  return acc;
}

fn sampleVelocity(p: vec3f, base: u32) -> vec3f {
  return vec3f(sampleComponent(0u, p, base), sampleComponent(1u, p, base), sampleComponent(2u, p, base));
}
`;

/** Trilinear sampling of gridVel: `sampleComponent(axis, p, base)`, `sampleVelocity(p, base)`
 * (base 0: the new velocities, numFaces: the old). */
export const SAMPLE_WGSL = /* wgsl */ `
${GLOBAL_FETCH8_WGSL("fetchVel8", "base: u32", "gridVel[base + faceIndex(axis, c0 + o)]")}
${SAMPLE_CORE_WGSL}`;

/** Two-phase G2P: trilinear sampling weighted by each face's liquid fraction phi, so liquid
 * particles take the liquid's velocity. With plain trilinear weights, particles at the
 * interface also sample air-dominated faces -- which, being ~100x lighter, receive ~100x the
 * pressure correction -- and get flung (measured: 4.5 m/s particle speeds in a glugging tank
 * that should be near rest). Needs `gridVel` and `facePhi`. */
const SAMPLE_LIQUID_CORE_WGSL = /* wgsl */ `
fn sampleLiquidComponent(axis: u32, p: vec3f, base: u32) -> f32 {
  let d = faceDims(axis);
  let g = clamp(faceSpace(axis, p), vec3f(0.0), vec3f(d - vec3i(1)));
  let c0 = min(vec3i(floor(g)), d - vec3i(2));
  let t = g - vec3f(c0);
  let vel = fetchVel8(axis, c0, base);
  let phi = fetchPhi8(axis, c0);
  var acc = 0.0;
  var wsum = 0.0;
  for (var n = 0u; n < 8u; n = n + 1u) {
    let o = vec3i(i32(n & 1u), i32((n >> 1u) & 1u), i32((n >> 2u) & 1u));
    let w3 = mix(1.0 - t, t, vec3f(o));
    let w = w3.x * w3.y * w3.z * (phi[n] + 1e-3);
    acc = acc + w * vel[n];
    wsum = wsum + w;
  }
  return acc / max(wsum, 1e-12);
}

fn sampleLiquidVelocity(p: vec3f, base: u32) -> vec3f {
  return vec3f(sampleLiquidComponent(0u, p, base), sampleLiquidComponent(1u, p, base), sampleLiquidComponent(2u, p, base));
}
`;

/** SAMPLE_LIQUID_CORE_WGSL reading facePhi from global memory (with SAMPLE_WGSL's fetchVel). */
export const SAMPLE_LIQUID_WGSL = /* wgsl */ `
${GLOBAL_FETCH8_WGSL("fetchPhi8", "", "facePhi[faceIndex(axis, c0 + o)]")}
${SAMPLE_LIQUID_CORE_WGSL}`;

/** WGSL `fn <name>(axis: u32, c0: vec3i<, extra>) -> array<f32, 8>`: `read` (in terms of
 * axis, c0 and the corner offset o) at each corner of a 2x2x2 face stencil. */
export function GLOBAL_FETCH8_WGSL(name: string, extra: string, read: string): string {
  return `fn ${name}(axis: u32, c0: vec3i${extra ? `, ${extra}` : ""}) -> array<f32, 8> {
  var v: array<f32, 8>;
  for (var n = 0u; n < 8u; n = n + 1u) {
    let o = vec3i(i32(n & 1u), i32((n >> 1u) & 1u), i32((n >> 2u) & 1u));
    v[n] = ${read};
  }
  return v;
}`;
}

export const LINEAR_ENTRY = `@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let id = linearId(gid, nwg);`;

/** Algorithm 1 lines 9-16, one particle: `fn depositParticle(id)` hands each face the
 * particle's mass and momentum contribution under the separable space-time kernel
 * W_S * W_T (Eq. 6), already quantized to fixed point (ACCUM_SCALE), by calling
 * `fn deposit(axis: u32, c: vec3i, f: u32, mass: i32, momentum: i32)` -- which the kernel
 * defines. Needs `positions` and `velocities` bound. Quantizing per deposit makes the face
 * sums plain integer sums, the same in any order (deterministic whatever the scheme). */
export const DEPOSIT_PARTICLE_WGSL = /* wgsl */ `
fn toAccum(value: f32) -> i32 {
  // Clamped far above any real deposit, so a wild particle cannot wrap a face's sum.
  return i32(round(clamp(value, -256.0, 256.0) * ACCUM_SCALE));
}
fn depositParticle(id: u32) {
  let pos4 = positions[id];
  if (pos4.x < 0.0) { return; } // dead (narrow band, drains)
  let p = pos4.xyz;
  let vel4 = velocities[id];
  let v = vel4.xyz;
  // Sample time t_p = t_n - residual; tau in units of the previous step (Eq. 8). Divided by
  // the kernel's mean weight for this particle's jitter strength (stored in vel.w by
  // g2pAdvect), so the mass estimate stays unbiased in calm, un-jittered regions too
  // (stflip.ts temporalMeanWeight, the paper's Sec. 3.10 rescaling).
  let g2 = vel4.w * vel4.w;
  let meanWeight = (945.0 + 105.0 * g2 - 21.0 * g2 * g2 - 5.0 * g2 * g2 * g2) / 1024.0;
  let wT = temporalKernel(-pos4.w / params.dtPrev) * POLY6_NORM3 / meanWeight;
  if (wT <= 0.0) { return; }
  for (var axis = 0u; axis < 3u; axis = axis + 1u) {
    let g = faceSpace(axis, p);
    let c0 = vec3i(floor(g));
    for (var n = 0u; n < 8u; n = n + 1u) {
      let c = c0 + vec3i(i32(n & 1u), i32((n >> 1u) & 1u), i32((n >> 2u) & 1u));
      if (!faceInRange(axis, c)) { continue; }
      let r = abs(g - vec3f(c));
      let w = poly6(r.x) * poly6(r.y) * poly6(r.z) * wT;
      if (w <= 0.0) { continue; }
      deposit(axis, c, faceIndex(axis, c), toAccum(w), toAccum(w * v[axis]));
    }
  }
}`;

/** P2G with one invocation per particle, depositing straight into the global accumulator:
 * 48 global atomics per particle (see p2g.ts for the tiled version). */
export function p2gSource(cfg: ShaderConfig): string {
  return `${prelude(cfg)}
@group(0) @binding(1) var<storage, read> positions: array<vec4f>;
@group(0) @binding(2) var<storage, read> velocities: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> accum: array<atomic<i32>>;
fn deposit(axis: u32, c: vec3i, f: u32, mass: i32, momentum: i32) {
  atomicAdd(&accum[f], mass);
  atomicAdd(&accum[params.numFaces + f], momentum);
}
${DEPOSIT_PARTICLE_WGSL}
${LINEAR_ENTRY}
  if (id >= params.numParticles) { return; }
  depositParticle(id);
}
`;
}

/** Eq. 9 + Eq. 13 + external forces: slab-collapsed face velocity P/m, the face phase field
 * phi_f from the same mass accumulator, validity (under-sampled faces get extrapolated),
 * and gravity. Saves the pre-force velocity at [numFaces, 2*numFaces) for the FLIP delta. */
/** Every face's aperture (faceAperture), once: the solids never move, and normalize and
 * classify read every face's every step -- evaluated there, the scene's signed distance field
 * at 4 corners a face (8 a cell) was a third of a flooded street's step. */
export function aperturesSource(cfg: ShaderConfig): string {
  return `${prelude(cfg)}
@group(0) @binding(1) var<storage, read_write> apertures: array<f32>;
${LINEAR_ENTRY}
  if (id >= params.numFaces) { return; }
  let fc = faceCoords(id);
  apertures[id] = faceAperture(u32(fc.w), fc.xyz);
}
`;
}

export function normalizeSource(cfg: ShaderConfig): string {
  return `${prelude(cfg)}
@group(0) @binding(1) var<storage, read> accum: array<i32>;
@group(0) @binding(2) var<storage, read_write> gridVel: array<f32>;
@group(0) @binding(3) var<storage, read_write> facePhi: array<f32>;
@group(0) @binding(4) var<storage, read_write> valid: array<u32>;
@group(0) @binding(5) var<storage, read_write> beta: array<f32>;
@group(0) @binding(6) var<storage, read> apertures: array<f32>;
${cfg.twoPhase ? "@group(0) @binding(7) var<storage, read> airVel: array<f32>;" : ""}
${cfg.uniFluids ? "@group(0) @binding(8) var<storage, read_write> faceFrac: array<f32>;" : ""}
${LINEAR_ENTRY}
  if (id >= params.numFaces) { return; }
  let fc = faceCoords(id);
  let axis = u32(fc.w);
  let m = fromAccum(accum[id]);
  // A face partly in a solid gathers mass from its open part only: full there means its
  // aperture's share of a full face's mass. (Closed faces, the tank walls among them, keep
  // the plain measure.)
  let aperture = apertures[id];
  let closed = aperture == 0.0;
  let share = select(1.0, max(aperture, 0.25), aperture > 0.0);
  let phi = min(sqrt(max(m, 0.0) / (params.etaM0 * share)), 1.0);
  var u = 0.0;
  var ok = 0u;
  if (closed) {
    // (a moving body's face moves with it; the tank's walls and static solids are at rest)
    u = solidFaceVelocity(axis, fc.xyz);
    ok = 1u;
  } else {
${cfg.uniFluids ? `    // Two fluids (unifluids.ts): the liquid's own face velocity -- the air's (advected into
    // airVel) where no liquid reached -- and its linear volume fraction. Gravity is added by
    // the face solve, to both phases.
    u = select(airVel[id], fromAccum(accum[params.numFaces + id]) / m, m > params.massEps);
    ok = 1u;` : cfg.twoPhase ? `    // Two-phase: face momentum is the density-weighted mix of the liquid particles' (P/m)
    // and the air's (advected on the grid), rho(phi) u = phi u_l + rho_g (1 - phi) u_g.
    // Pure air faces carry the air velocity, so every face is defined -- no extrapolation.
    let uLiquid = select(0.0, fromAccum(accum[params.numFaces + id]) / m, m > params.massEps);
    let airWeight = params.airDensity * (1.0 - phi);
    u = (phi * uLiquid + airWeight * airVel[id]) / max(phi + airWeight, 1e-12);
    ok = 1u;` : `    if (m > params.massEps) {
      u = fromAccum(accum[params.numFaces + id]) / m;
      ok = 1u;
    }`}
  }
  facePhi[id] = phi;
${cfg.uniFluids ? `  // The liquid's volume fraction: linear (m / m0) below phi_UR, where it sets spray's drag
  // and the dispersed test; above, ramped to exactly 1 at half a face's mass, where facePhi
  // saturates too. Left linear up to 1, the bulk's sampling noise (m / m0 ~ 1 +- 10%) read
  // as air in the water: a noisy face density, whose baroclinic torque under gravity set a
  // still pool moving (measured: 60% of its particles past 0.1 m/s after 1.5 s).
  const UF_PHI_UR: f32 = ${cfg.uniFluids.phiUR.toFixed(6)};
  let lin = max(m, 0.0) / (params.m0 * share);
  let full = params.etaM0 / params.m0;
  let frac = select(min(UF_PHI_UR + (lin - UF_PHI_UR) * (1.0 - UF_PHI_UR) / (full - UF_PHI_UR), 1.0), lin, lin <= UF_PHI_UR);
  faceFrac[id] = select(frac, 0.0, closed);` : ""}
  // Pressure-solve coefficient (Eq. 15), weighted by the face's aperture (Batty et al. 2007):
  // 0 through solids.
  beta[id] = aperture * faceBeta(phi);
  gridVel[params.numFaces + id] = u;
  if (!closed && ${cfg.uniFluids ? "false" : "true"}) {
    u = u + params.gravity[axis] * params.dt;
  }
  gridVel[id] = u;
  valid[id] = ok;
}
`;
}

/** WGSL \`extrapolateFace(axis, fc, id)\`: one layer of velocity extrapolation at one face.
 * An invalid face takes the mean of its valid same-component neighbours. Validity is read
 * from ping-pong half \`src\` and written to the other, and only faces read as invalid get
 * a velocity, so a pass never races with the valid neighbours it reads.
 * \`neighbourValid\` is a WGSL bool expression of \`c\` (the neighbour's coords), \`f\` (its
 * index) and \`SRC\` (the half to read). */
export function extrapolateFaceWgsl(velBase: "new" | "old", src: 0 | 1, neighbourValid = "valid[SRC + f] != 0u"): string {
  return `
fn extrapolateFace(axis: u32, fc: vec3i, id: u32) {
  let VEL: u32 = ${velBase === "new" ? "0u" : "params.numFaces"};
  let SRC: u32 = ${src === 0 ? "0u" : "params.numFaces"};
  let DST: u32 = ${src === 0 ? "params.numFaces" : "0u"};
  if (valid[SRC + id] != 0u) {
    valid[DST + id] = 1u;
    return;
  }
  var sum = 0.0;
  var count = 0.0;
  for (var n = 0u; n < 6u; n = n + 1u) {
    var o = vec3i(0);
    o[n / 2u] = select(-1, 1, (n & 1u) == 1u);
    let c = fc + o;
    if (!faceInRange(axis, c)) { continue; }
    let f = faceIndex(axis, c);
    if (${neighbourValid}) {
      sum = sum + gridVel[VEL + f];
      count = count + 1.0;
    }
  }
  if (count > 0.0) {
    gridVel[VEL + id] = sum / count;
    valid[DST + id] = 1u;
  } else {
    valid[DST + id] = 0u;
  }
}`;
}

/** One layer of velocity extrapolation over every face of the grid. */
export function extrapolateSource(cfg: ShaderConfig, velBase: "new" | "old", src: 0 | 1): string {
  return `${prelude(cfg)}
@group(0) @binding(1) var<storage, read_write> gridVel: array<f32>;
@group(0) @binding(2) var<storage, read_write> valid: array<u32>;
${extrapolateFaceWgsl(velBase, src)}
${LINEAR_ENTRY}
  if (id >= params.numFaces) { return; }
  let fc = faceCoords(id);
  extrapolateFace(u32(fc.w), fc.xyz, id);
}
`;
}

const CELL_WGSL = /* wgsl */ `

// cellType bits: 1 = pressure unknown (liquid, or air in two-phase scenes), 2 = liquid.
fn isFluid(c: vec3i) -> bool {
  return cellInRange(c) && (cellType[cellIndex(c)] & 1u) != 0u;
}

fn isLiquid(c: vec3i) -> bool {
  return cellInRange(c) && (cellType[cellIndex(c)] & 2u) != 0u;
}

// The face between cell c and its neighbour in direction n (0..5: -x,+x,-y,+y,-z,+z).
fn neighbourFace(c: vec3i, n: u32) -> vec4i {
  let axis = n / 2u;
  var fc = c;
  if ((n & 1u) == 1u) { fc[axis] = fc[axis] + 1; }
  return vec4i(fc, i32(axis));
}

fn neighbourCell(c: vec3i, n: u32) -> vec3i {
  var o = vec3i(0);
  o[n / 2u] = select(-1, 1, (n & 1u) == 1u);
  return c + o;
}
`;

/** Sec. 3.7: classify cells from the phase field (liquid iff the cell-centred phi >= 0.5,
 * otherwise a p = 0 Dirichlet cell), and build the PPE right-hand side (Eq. 14) scaled by
 * dx^2: b = -(dx/dt) * (sum of signed face velocities - dx * targetDivergence).
 *
 * targetDivergence is a volume-drift correction that is NOT part of ST-FLIP. FLIP particles
 * slowly pack denser than they were seeded (measured here without it: 8 -> 9 particles per
 * bulk cell over ~40 s of dam break, i.e. ~6% volume loss), because a divergence-free grid
 * velocity does not make interpolated particle motion exactly volume-preserving. Cells get a
 * divergence target densityCorrection * (rho - 1) / dt -- the classic density-correction
 * source term -- solved in the same PPE, no extra solve. rho comes for free: the ST-FLIP mass
 * accumulators are an unbiased per-face mass estimate with expectation m0 (see stflip.ts
 * referenceMass), so rho = mean face mass / m0.
 *
 * The correction is signed (rho - 1) and applied only to cells whose six neighbours are all
 * liquid or wall: the density estimate is Monte Carlo noise around 1, so correcting only
 * rho > 1 rectifies that noise into a systematic expansion (measured: it over-inflated the
 * resting pool by ~11%), while surface cells are legitimately part-full and would otherwise
 * be pulled inward. The term itself is added by volumeCorrectionSource, the first kernel that
 * can see every cell's type. */
export function classifySource(cfg: ShaderConfig): string {
  return `${prelude(cfg)}
@group(0) @binding(1) var<storage, read> facePhi: array<f32>;
@group(0) @binding(2) var<storage, read> gridVel: array<f32>;
@group(0) @binding(3) var<storage, read_write> cellType: array<u32>;
@group(0) @binding(4) var<storage, read_write> rhs: array<f32>;
@group(0) @binding(5) var<storage, read> apertures: array<f32>;
${cfg.uniFluids ? "@group(0) @binding(6) var<storage, read> beta: array<f32>;" : ""}
${cfg.uniFluids?.airBand ? `@group(0) @binding(7) var<storage, read> airBand: array<u32>;
fn simulated(c: vec3i) -> bool {
  return cellInRange(c) && airBand[cellIndex(c)] != 0u && !sceneSink(cellCenter(c));
}` : cfg.uniFluids ? `fn simulated(c: vec3i) -> bool {
  return cellInRange(c) && !sceneSink(cellCenter(c));
}` : ""}
${CELL_WGSL}
${LINEAR_ENTRY}
  if (id >= params.numCells) { return; }
  let c = cellCoords(id);
  var ghost = 0.0;
  // The liquid fraction over the cell's open faces, and the flux out through them (each face
  // weighted by its aperture; solids are at rest).
  var phi = 0.0;
  var open = 0.0;
  var div = 0.0;
  for (var n = 0u; n < 6u; n = n + 1u) {
    let fc = neighbourFace(c, n);
    let f = faceIndex(u32(fc.w), fc.xyz);
    let aperture = apertures[f];
    phi = phi + aperture * facePhi[f];
    open = open + aperture;
    // (and through its closed part, the solids' own: 0 but where a body moves)
    var flux = aperture * gridVel[f];
    if (aperture < 1.0) { flux = flux + (1.0 - aperture) * solidFaceVelocity(u32(fc.w), fc.xyz); }
    div = div + select(-1.0, 1.0, (n & 1u) == 1u) * flux;
${cfg.uniFluids ? `    // Past an open side or the air band: the air's hydrostatic pressure (the solve takes
    // those cells as p = 0). Solid neighbours have beta 0.
    let nc = neighbourCell(c, n);
    if (!simulated(nc)) { ghost = ghost + beta[f] * ghostPressure(nc); }` : ""}
  }
  // Solid exactly when every face is closed (see solidPredicatesWgsl).
  let solid = open == 0.0;
  let liquid = !solid && phi >= 0.5 * open;
  // Free surface: air is empty space (p = 0), so only liquid cells are unknowns. Two-phase:
  // air is simulated too, so every non-solid cell is.
  let unknown = ${cfg.uniFluids ? "!solid && simulated(c)" : cfg.twoPhase ? "!solid" : "liquid"};
  cellType[id] = select(0u, 1u, unknown) | select(0u, 2u, liquid);
  // The volume-correction term is added by volumeCorrectionSource, once every cell's type is known.
  rhs[id] = select(0.0, -div * params.dx / params.dt + ghost, unknown);
}
`;
}

/** Eq. 16: u -= dt * beta * grad p on every face touching a liquid cell (valid afterwards);
 * faces between two air cells become invalid and are extrapolated next. */
export function projectSource(cfg: ShaderConfig): string {
  return `${prelude(cfg)}
@group(0) @binding(1) var<storage, read> beta: array<f32>;
@group(0) @binding(2) var<storage, read> cellType: array<u32>;
@group(0) @binding(3) var<storage, read> pressure: array<f32>;
@group(0) @binding(4) var<storage, read_write> gridVel: array<f32>;
@group(0) @binding(5) var<storage, read_write> valid: array<u32>;
@group(0) @binding(6) var<storage, read> apertures: array<f32>;
${CELL_WGSL}
${LINEAR_ENTRY}
  if (id >= params.numFaces) { return; }
  let fc = faceCoords(id);
  let axis = u32(fc.w);
  let aperture = apertures[id];
  if (aperture == 0.0) {
    gridVel[id] = solidFaceVelocity(axis, fc.xyz);
    valid[id] = 1u;
    return;
  }
  let cPlus = fc.xyz;
  var cMinus = fc.xyz;
  cMinus[axis] = cMinus[axis] - 1;
  let plusFluid = isFluid(cPlus);
  let minusFluid = isFluid(cMinus);
  // (Two-phase scenes: both are always unknowns here, so no face is left invalid.)
  if (!plusFluid && !minusFluid) {
    valid[id] = 0u;
    return;
  }
  let pPlus = select(0.0, pressure[cellIndex(cPlus)], plusFluid);
  let pMinus = select(0.0, pressure[cellIndex(cMinus)], minusFluid);
  // x is the pressure itself (classify scaled both sides of Eq. 14 by dx^2), so this is
  // exactly Eq. 16: u -= dt * beta * (p+ - p-) / dx, which zeroes each liquid cell's
  // discrete divergence.
  // (beta carries the face's aperture for the solve; the velocity update does not.)
  gridVel[id] = gridVel[id] - params.dt * beta[id] / aperture * (pPlus - pMinus) / params.dx;
  valid[id] = 1u;
}
`;
}

/** Algorithm 1 lines 22-28: FLIP/PIC grid-to-particle, then ST-FLIP's jittered-time
 * advection (Eqs. 10-12) with locally sub-stepped RK2 (local CFL <= 1). The time residual
 * rides in position.w. */
export function g2pAdvectSource(
  cfg: ShaderConfig,
  tiled?: { numTiles: number; tileWgsl: (firstBinding: number) => string },
  range?: { firstSlot: number },
): string {
  const sampling = tiled
    ? `${tiled.tileWgsl(cfg.twoPhase ? 5 : 4)}
${SAMPLE_CORE_WGSL}
${cfg.twoPhase ? SAMPLE_LIQUID_CORE_WGSL : ""}`
    : `${SAMPLE_WGSL}
${cfg.twoPhase ? SAMPLE_LIQUID_WGSL : ""}`;
  return `${prelude(cfg)}
@group(0) @binding(1) var<storage, read_write> positions: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> velocities: array<vec4f>;
@group(0) @binding(3) var<storage, read> gridVel: array<f32>;
${cfg.twoPhase ? "@group(0) @binding(4) var<storage, read> facePhi: array<f32>;" : ""}
${HASH_WGSL}
${sampling}
${cfg.twoPhase ? "" : "fn sampleLiquidVelocity(p: vec3f, base: u32) -> vec3f { return sampleVelocity(p, base); }"}
${cfg.seaDepartureWgsl ?? "fn seaDepartureAt(xz: vec2f) -> vec4f { return vec4f(0.0); }"}

// Collisions: a substep that ends inside a solid (or within a hair of it) is pushed back out
// along the solid's normal, keeping the motion along the surface -- the particle slides.
fn slideOutOfSolids(prev: vec3f, next: vec3f) -> vec3f {
  let skin = 0.05 * params.dx;
  let d = sceneSdf(next);
  if (d >= skin) { return next; }
  let q = next + solidNormal(next) * (skin - d);
  // A field too rough to step out of in one go (a thin sliver of solid): stay put.
  return select(prev, q, sceneSdf(q) >= 0.0);
}

fn g2pAdvect(id: u32) {
  let pos4 = positions[id];
  if (pos4.x < 0.0) { return; } // dead (narrow band, drains)
  var p = pos4.xyz;
  let residual = pos4.w;

  let uNew = sampleLiquidVelocity(p, 0u);
  let uOld = sampleLiquidVelocity(p, params.numFaces);
  let vFlip = velocities[id].xyz + (uNew - uOld);
  // PIC within a cell of a solid, FLIP beyond: at a cut-cell boundary the old and new grid
  // velocities a particle samples come from faces the solve treats differently, so FLIP's
  // increments there do not cancel, and a particle wedged against the solid (moved by the
  // grid, not by its own velocity) accumulated them -- 3-5 m/s against the lagoon's reef.
  let nearSolid = smoothstep(0.0, params.dx, sceneSdf(p));
  var v = mix(uNew, vFlip, params.flipRatio * nearSolid);
  // The sea's wave generation zone (sea.ts).
  v = seaRelax(p, v, seaDepartureAt(p.xz));

  // Interactive hand (Tide UI, not part of the method): a smooth-falloff blend toward the
  // hand velocity, the way dragging a paddle through water entrains what it touches.
  if (params.handStrength > 0.0) {
    let reach = 1.0 - smoothstep(0.0, params.handRadius, length(p - params.hand));
    v = mix(v, params.handVel, params.handStrength * reach * reach);
  }

  // Eqs. 10-11 with adaptive attenuation (see stflip.ts jitterStep/jitterGamma).
  let localCfl = clamp(length(v) * params.dt * params.invDx, 0.0, 1.0);
  let gamma = params.jitter * localCfl * localCfl * (3.0 - 2.0 * localCfl);
  let xi = rand01(pcgHash(id ^ pcgHash(params.step ^ pcgHash(params.seed)))) - 0.5;
  let dtAct = clamp(params.dt + residual + gamma * xi * params.dt, 0.0, 2.0 * params.dt);
  let newResidual = params.dt + residual - dtAct;

  // Sub-stepped midpoint advection through the projected field, local CFL <= 1.
  let travel = length(uNew) * dtAct * params.invDx;
  let substeps = clamp(u32(ceil(travel)), 1u, params.maxSubsteps);
  let h = dtAct / f32(substeps);
  let margin = 0.01 * params.dx;
  for (var s = 0u; s < substeps; s = s + 1u) {
    let prev = p;
    let k1 = sampleLiquidVelocity(p, 0u);
    let mid = clampToTank(p + 0.5 * h * k1, margin);
    p = p + h * sampleLiquidVelocity(mid, 0u);
    p = clampToTank(p, margin);
    p = slideOutOfSolids(prev, p);
  }
  // Touching a solid (slideOutOfSolids put it back on the surface): drop the velocity into
  // it. The position was corrected but the carried velocity was not, so a particle resting
  // on a slope kept heading into it, and FLIP's increments (u_new - u_old) added gravity to
  // that every step -- swash on the lagoon's beach reached 5-19 m/s within seconds, and the
  // CFL-limited step shrank until the frame loop fell into slow motion.
  if (sceneSdf(p) < 0.1 * params.dx) {
    let n = solidNormal(p);
    // (relative to the solid: a moving body's face pushes what it meets)
    v = v - min(dot(v - solidVelocityAt(p), n), 0.0) * n;
  }
${cfg.speedLimit ? `  // Scene.speedLimit: the backstop on a runaway particle (the CFL step follows the fastest one).
  v = v * min(1.0, ${cfg.speedLimit.toFixed(6)} / max(length(v), 1e-6));
` : ""}  // Drained, or gone out through an open side.
  if (sceneSink(p) || any(p < vec3f(0.0)) || any(p > params.domain)) {
    // Drained: dead with zero velocity (the max-speed reduction reads it).
    positions[id] = vec4f(-1.0);
    velocities[id] = vec4f(0.0);
    return;
  }
  positions[id] = vec4f(p, newResidual);
  velocities[id] = vec4f(v, gamma);
}
${
  tiled
    ? `@compute @workgroup_size(${G2P_TILE_WG})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {
  let count = tileWorkgroupBegin(wid.x + wid.y * nwg.x, li);
  if (count == 0u) { return; }
  stageTileFaces(li);
  workgroupBarrier();
  for (var k = li; k < count; k = k + ${G2P_TILE_WG}u) { g2pAdvect(tileParticle(k)); }
}`
    : range
      ? `// The particles from nbCounts[${range.firstSlot}] on (narrowband.ts: reseeded this step).
@group(0) @binding(${cfg.twoPhase ? 5 : 4}) var<storage, read> nbCounts: array<u32>;
${LINEAR_ENTRY}
  let first = nbCounts[${range.firstSlot}u];
  if (id >= params.numParticles - min(first, params.numParticles)) { return; }
  g2pAdvect(first + id);
}`
      : `${LINEAR_ENTRY}
  if (id >= params.numParticles) { return; }
  g2pAdvect(id);
}`
}
`;
}

/** Workgroup size of the tiled G2P (one workgroup per particle tile). */
export const G2P_TILE_WG = 256;

/** Narrow band, at the start: both gridVel fields set to the scene's initial velocity
 * (`initialVelocityWgsl` defines `fn sceneInitialVelocity(p: vec3f) -> vec3f`) at every face.
 * The grid-carried liquid has no particles to carry it; its first deposit reads the grid. */
export function initialVelocitySource(cfg: ShaderConfig, initialVelocityWgsl: string): string {
  return `${prelude(cfg)}
@group(0) @binding(1) var<storage, read_write> gridVel: array<f32>;
${initialVelocityWgsl}
${LINEAR_ENTRY}
  if (id >= params.numFaces) { return; }
  let fc = faceCoords(id);
  let axis = u32(fc.w);
  var x = (vec3f(fc.xyz) + vec3f(0.5)) * params.dx;
  x[axis] = x[axis] - 0.5 * params.dx;
  let u = sceneInitialVelocity(x)[axis];
  gridVel[id] = u;
  gridVel[params.numFaces + id] = u;
}
`;
}

/** Two-phase only: semi-Lagrangian (RK2 back-trace) self-advection of the previous step's
 * projected grid velocity -- the air's momentum carried forward, since air has no particles.
 * Liquid faces get their momentum from P2G instead; normalizeSource mixes the two by density. */
export function advectAirSource(cfg: ShaderConfig): string {
  return `${prelude(cfg)}
@group(0) @binding(1) var<storage, read> gridVel: array<f32>;
@group(0) @binding(2) var<storage, read_write> airVel: array<f32>;
${SAMPLE_WGSL}
${LINEAR_ENTRY}
  if (id >= params.numFaces) { return; }
  let fc = faceCoords(id);
  let axis = u32(fc.w);
  if (isSolidFace(axis, fc.xyz)) {
    airVel[id] = 0.0;
    return;
  }
  var x = (vec3f(fc.xyz) + vec3f(0.5)) * params.dx;
  x[axis] = x[axis] - 0.5 * params.dx;
  let mid = clamp(x - 0.5 * params.dt * sampleVelocity(x, 0u), vec3f(0.0), params.domain);
  let back = clamp(x - params.dt * sampleVelocity(mid, 0u), vec3f(0.0), params.domain);
  airVel[id] = sampleComponent(axis, back, 0u);
}
`;
}

/** Adds the volume-drift correction (see classifySource's doc comment) to the right-hand
 * side. Its own pass -- after classify (it needs every neighbour's type) and before the
 * sealed-domain mean removal (which must see the final right-hand side, or the system is
 * inconsistent and CG diverges: measured, divergence grew 10^6-fold at 480 iterations).
 *
 * Two-phase (sealed) scenes pair each cell's correction with an equal and opposite one in the
 * first air cell above it (within AIR_SEARCH cells; none found, no correction), accumulated
 * in `shift` and applied by airShiftSource: air squeezed out of under-dense water rises into
 * the air right above it -- the bubble it came from, or the air over a splash. Paired locally
 * the correction adds no volume anywhere. Balanced globally instead (by the mean removal, or
 * evenly from all pure-air cells) it moved volume between the tanks, pumping air up the pipe
 * and stalling the glug (measured: drainage stopped at 2-5%). Without any correction,
 * splashed water in glugging's lower tank stays a ~40%-dense foam indefinitely: the phase
 * field saturates (phi = sqrt(m / (0.5 m0)) reads 3/8 particle density as 87% liquid), so the
 * mixture acts as near-incompressible water and its trapped air never separates. */
export function volumeCorrectionSource(cfg: ShaderConfig): string {
  return `${prelude(cfg)}
@group(0) @binding(1) var<storage, read> cellType: array<u32>;
@group(0) @binding(2) var<storage, read_write> rhs: array<f32>;
@group(0) @binding(3) var<storage, read> accum: array<i32>;
${cfg.twoPhase ? `@group(0) @binding(4) var<storage, read_write> shift: array<atomic<i32>>;
const AIR_SEARCH: i32 = 16;` : ""}
${cfg.narrowBand ? `@group(0) @binding(4) var<storage, read> virtualCells: array<u32>;
@group(0) @binding(5) var<storage, read> virtualMass: array<i32>;
${NEAR_VIRTUAL_WGSL}` : ""}
${CELL_WGSL}
${cfg.narrowBand ? VIRTUAL_EXCESS_WGSL : ""}
// Volume-drift correction (see classifySource's doc comment): a signed divergence target
// for cells with liquid (or wall) at least two cells deep in every direction, added to the
// dx^2-scaled right-hand side. One cell deep is not enough: the face shared with a
// part-full surface cell under-reads mass, which measurably pulled a still pool's surface
// ~3% low.
const DENSITY_TOLERANCE: f32 = 0.02;

fn volumeCorrection(c: vec3i) -> f32 {
  var mass = 0.0;
  var faces = 0.0;
  for (var n = 0u; n < 6u; n = n + 1u) {
    let fc = neighbourFace(c, n);
    let axis = u32(fc.w);
    // Wall faces only collect deposits from one side and would under-read density.
    if (isSolidFace(axis, fc.xyz)) { continue; }
    let nc = neighbourCell(c, n);
    if (!isLiquid(nc)) { return 0.0; }
    let nn = neighbourCell(nc, n);
    if (!isSolidCell(nn) && !isLiquid(nn)) { return 0.0; }
    mass = mass + fromAccum(accum[faceIndex(axis, fc.xyz)]);
    faces = faces + 1.0;
  }
  let rho = mass / max(faces * params.m0, 1e-6);
  // Symmetric dead-band: the estimator itself is ~1% off on near-regular particle layouts
  // (a kernel sum over a lattice only approximates its integral), and correcting that would
  // compress a perfectly still pool -- measured: 8.00 -> 8.10 particles per cell.
  let excess = sign(rho - 1.0) * max(abs(rho - 1.0) - DENSITY_TOLERANCE, 0.0);
  let targetDiv = params.densityCorrection * excess / params.dt;
  return params.dx * params.dx * targetDiv / params.dt;
}

${LINEAR_ENTRY}
  if (id >= params.numCells) { return; }
  let c = cellCoords(id);
  if (!isLiquid(c)) { return; }
${cfg.narrowBand ? `  if (nearVirtual(c)) {
    // (deep in the virtual region: from the mass it carries; see VIRTUAL_EXCESS_WGSL)
    rhs[id] = rhs[id] + params.dx * params.dx * params.densityCorrection * virtualExcess(c) / (params.dt * params.dt);
    return;
  }` : ""}
${cfg.twoPhase ? `  // The first air cell above; none within reach (deep water under a sealed lid): no correction.
  for (var k = 1; k <= AIR_SEARCH; k = k + 1) {
    let a = c + vec3i(0, k, 0);
    if (isSolidCell(a)) { return; }
    if (!isLiquid(a)) {
      // Fixed point (ACCUM_SCALE) so the pair cancels exactly and sums are order-independent.
      let q = i32(round(volumeCorrection(c) * ACCUM_SCALE));
      if (q == 0) { return; }
      rhs[id] = rhs[id] + f32(q) * INV_ACCUM_SCALE;
      atomicAdd(&shift[cellIndex(a)], -q);
      return;
    }
  }` : `  rhs[id] = rhs[id] + volumeCorrection(c);`}
}
`;
}

/** Two-phase: applies the air side of the volume correction's pairs (see
 * volumeCorrectionSource) to the right-hand side. */
export function airShiftSource(cfg: ShaderConfig): string {
  return `${prelude(cfg)}
@group(0) @binding(1) var<storage, read_write> rhs: array<f32>;
@group(0) @binding(2) var<storage, read> shift: array<i32>;
${LINEAR_ENTRY}
  if (id >= params.numCells) { return; }
  let q = shift[id];
  if (q != 0) { rhs[id] = rhs[id] + fromAccum(q); }
}
`;
}

// ---- Surface tension ------------------------------------------------------------------------
//
// Not part of ST-FLIP (the paper has none); a Tide extension. The interface carries a pressure
// jump p_liquid - p_air = sigma * kappa (Young-Laplace). It is applied as a force on the grid
// velocities before the pressure solve, in the same discretization as the solve's pressure
// gradient (u_f -= dt * beta_f * grad p), so a resting interface is balanced by the pressure
// the solve then finds:
//
//   u_f += dt * sigma * beta_f * kappa_f * (H+ - H-) / dx
//
// where H is a liquid indicator per cell. Free-surface scenes use the solve's own sharp
// liquid/air classification (cell phi >= 0.5) -- equivalent to the ghost-fluid pressure jump
// at the surface (Enright et al. 2003). Two-phase scenes use the continuous cell phi -- the
// continuum surface force of Brackbill et al. (1992), F = sigma * kappa * grad H.
//
// kappa = -div(n), n = grad(phi~) / |grad(phi~)|, from the cell phi smoothed twice with a
// 3x3x3 binomial filter (the particle-derived phase field is Monte Carlo noisy, and noise
// is exactly what a second derivative amplifies). Solid cells are left out of the filter and
// the gradient, so walls neither look like a liquid surface nor pull on one (a neutral,
// 90-degree contact angle).
//
// Buffers: tension = [cell phi | smoothed A | smoothed B] (numCells each), then kappa
// overwrites A; normals = vec4(n, |grad phi~|) per cell.

/** Cell phi: the mean of the six face phi values (the same estimate classify uses). */
export function tensionPhiSource(cfg: ShaderConfig): string {
  return `${prelude(cfg)}
@group(0) @binding(1) var<storage, read> facePhi: array<f32>;
@group(0) @binding(2) var<storage, read_write> tension: array<f32>;
${LINEAR_ENTRY}
  if (id >= params.numCells) { return; }
  let c = cellCoords(id);
  var phi = 0.0;
  for (var axis = 0u; axis < 3u; axis = axis + 1u) {
    var up = c;
    up[axis] = up[axis] + 1;
    phi = phi + facePhi[faceIndex(axis, c)] + facePhi[faceIndex(axis, up)];
  }
  tension[id] = select(phi / 6.0, 0.0, isSolidCell(c));
}
`;
}

/** One 3x3x3 binomial (1-2-1) smoothing pass over non-solid cells, tension[src] -> tension[dst]
 * (src/dst are slots 0..2, in units of numCells). */
export function tensionSmoothSource(cfg: ShaderConfig, src: 0 | 1 | 2, dst: 0 | 1 | 2): string {
  return `${prelude(cfg)}
@group(0) @binding(1) var<storage, read_write> tension: array<f32>;
${LINEAR_ENTRY}
  if (id >= params.numCells) { return; }
  let c = cellCoords(id);
  let SRC = ${src}u * params.numCells;
  let DST = ${dst}u * params.numCells;
  if (isSolidCell(c)) {
    tension[DST + id] = 0.0;
    return;
  }
  var sum = 0.0;
  var wsum = 0.0;
  for (var n = 0u; n < 27u; n = n + 1u) {
    let o = vec3i(i32(n % 3u), i32((n / 3u) % 3u), i32(n / 9u)) - vec3i(1);
    let q = c + o;
    if (isSolidCell(q)) { continue; }
    let w3 = vec3f(2.0) - abs(vec3f(o));
    let w = w3.x * w3.y * w3.z;
    sum = sum + w * tension[SRC + cellIndex(q)];
    wsum = wsum + w;
  }
  tension[DST + id] = sum / wsum;
}
`;
}

/** Unit interface normal (pointing into the liquid) and gradient magnitude per cell, from
 * the smoothed phi in slot 2. One-sided differences next to solids. */
export function tensionNormalSource(cfg: ShaderConfig): string {
  return `${prelude(cfg)}
@group(0) @binding(1) var<storage, read> tension: array<f32>;
@group(0) @binding(2) var<storage, read_write> normals: array<vec4f>;
${LINEAR_ENTRY}
  if (id >= params.numCells) { return; }
  let c = cellCoords(id);
  if (isSolidCell(c)) {
    normals[id] = vec4f(0.0);
    return;
  }
  let S = 2u * params.numCells;
  let here = tension[S + id];
  var g = vec3f(0.0);
  for (var a = 0u; a < 3u; a = a + 1u) {
    var o = vec3i(0);
    o[a] = 1;
    let pOk = !isSolidCell(c + o);
    let mOk = !isSolidCell(c - o);
    let p = select(here, tension[S + cellIndex(c + o)], pOk);
    let m = select(here, tension[S + cellIndex(c - o)], mOk);
    let span = select(1.0, 2.0, pOk && mOk);
    g[a] = (p - m) / (span * params.dx);
  }
  let len = length(g);
  // Far from any interface the smoothed phi is flat and its direction is noise.
  let n = select(vec3f(0.0), g / len, len * params.dx > 0.02);
  normals[id] = vec4f(n, len);
}
`;
}

/** Curvature kappa = -div(n) per cell, into slot 1 (0 where there is no interface). Clamped
 * to what the grid can represent: a sphere two cells across has kappa = 2 / dx. */
export function tensionCurvatureSource(cfg: ShaderConfig): string {
  return `${prelude(cfg)}
@group(0) @binding(1) var<storage, read> normals: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> tension: array<f32>;
${LINEAR_ENTRY}
  if (id >= params.numCells) { return; }
  let c = cellCoords(id);
  let here = normals[id];
  var kappa = 0.0;
  if (here.w * params.dx > 0.02) {
    var div = 0.0;
    for (var a = 0u; a < 3u; a = a + 1u) {
      var o = vec3i(0);
      o[a] = 1;
      let pOk = !isSolidCell(c + o);
      let mOk = !isSolidCell(c - o);
      let p = select(here[a], normals[cellIndex(c + o)][a], pOk);
      let m = select(here[a], normals[cellIndex(c - o)][a], mOk);
      div = div + (p - m) / (select(1.0, 2.0, pOk && mOk) * params.dx);
    }
    kappa = clamp(-div, -2.0 * params.invDx, 2.0 * params.invDx);
  }
  tension[params.numCells + id] = kappa;
}
`;
}

/** The surface-tension force on every open face (see the section comment). */
export function tensionApplySource(cfg: ShaderConfig): string {
  return `${prelude(cfg)}
@group(0) @binding(1) var<storage, read> tension: array<f32>;
@group(0) @binding(2) var<storage, read> normals: array<vec4f>;
@group(0) @binding(3) var<storage, read> beta: array<f32>;
@group(0) @binding(4) var<storage, read_write> gridVel: array<f32>;

fn indicator(c: vec3i) -> f32 {
  if (isSolidCell(c)) { return 0.0; }
  let phi = tension[cellIndex(c)];
  return ${cfg.twoPhase ? "phi" : "select(0.0, 1.0, phi >= 0.5)"};
}
${LINEAR_ENTRY}
  if (id >= params.numFaces || params.surfaceTension <= 0.0) { return; }
  let fc = faceCoords(id);
  let axis = u32(fc.w);
  if (isSolidFace(axis, fc.xyz)) { return; }
  let cPlus = fc.xyz;
  var cMinus = fc.xyz;
  cMinus[axis] = cMinus[axis] - 1;
  let jump = indicator(cPlus) - indicator(cMinus);
  if (jump == 0.0) { return; }
  // Face curvature: the two cells' values, weighted by how much interface each one sees.
  let iPlus = cellIndex(cPlus);
  let iMinus = cellIndex(cMinus);
  let wPlus = normals[iPlus].w;
  let wMinus = normals[iMinus].w;
  let kPlus = tension[params.numCells + iPlus];
  let kMinus = tension[params.numCells + iMinus];
  let kappa = (wPlus * kPlus + wMinus * kMinus) / max(wPlus + wMinus, 1e-12);
  gridVel[id] = gridVel[id] + params.dt * params.surfaceTension * beta[id] / faceAperture(axis, fc.xyz) * kappa * jump * params.invDx;
}
`;
}
