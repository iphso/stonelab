// Path-traced liquid (P-3, liquids): the water app's surface, as LiquidRenderer builds it each frame
// (particles splatted into a density field on a grid twice the sim's), rendered by Monte Carlo path
// tracing instead of the realtime raymarch. Offline only (film scripts).
//
// Light transport, per sample per pixel:
//   camera    thin lens (depth of field), the pixel jittered; shutter motion blur: each path lives at
//             its own moment in the shutter (blurT), where the field is the frame's carried back along
//             the flow at cell centres (first order, as the fire tracer carries its gas)
//   surface   the density field's iso surface, found by a march (empty blocks skipped) refined by
//             bisection: a smooth dielectric (IOR 1.333; dielectric.ts), Fresnel reflection or
//             refraction picked at random, total internal reflection when past the critical angle.
//             The open sea outside the tank (ocean.ts swell + detail) is the same interface; its
//             normal is jittered by the slope variance the detail filtered away (a rough sea far off)
//   water     Beer-Lambert absorption by path length (the look's `absorption`), plus the look's `deep`
//             colour in-scattered along the way (the raymarch's model of the water's own scattering;
//             a bottomless sea is that colour all the way down)
//   foam      white water in the field (field.g: foam on the surface, bubbles under it) as a scattering
//             medium: bright, nearly white, forward-ish (Henyey-Greenstein), lit by the sun (NEE) and
//             by everything else through its scattered paths
//   spray     white water in the air (whitewater.ts, by its air share), splatted per render voxel
//             (SprayGrid): another scattering medium, droplets scattering forward
//   floor     the look's procedural floor and ground, Lambertian. Its sunlight comes from the sun pass
//             (liquid/sunlight.ts): light beam-traced from the sun through the liquid to the floor, so
//             the floor's NEE carries the water's caustics and shadows (a caustic map)
//   solids    the scene's SDF solids (the flooded street): their materials, sun through the sun pass too
//   meshes    pathtrace/mesh.ts instances (sets, floating debris): its materials and BRDF; sun by a
//             shadow ray that takes the liquid as straight-line absorption (no caustics on them)
//   sky       the look's sky (skyDome); the sun is a disc of `sunRadius`, seen only by paths that have
//             met nothing but interfaces (the camera's own, and its reflections and refractions:
//             glints); every other path gets the sun through NEE
//   glass     a tank's glass walls on the camera ray, as the raymarch draws them (their reflection of
//             the environment and what they pass); paths further on ignore them
//
// Units are the raymarch's: the sky's radiance as the look gives it, sunlight on a surface facing it
// sunScale x sunColor (0.7 pi: the raymarch's FLOOR_SUN for a Lambertian floor).
import type { LiquidRenderer } from "../liquid/renderer.js";
import { raymarchLibrary } from "../liquid/render-shaders.js";
import type { Mat4 } from "webgpu-compute-kit";
import { meshWgsl, MeshBuffers, MeshScene, type Placed } from "./mesh.js";
import { RESOLVE, RESOLVE_FEATURES } from "./fire.js";
import { DIELECTRIC_WGSL } from "./dielectric.js";
import { AIR_SCALE } from "@stonelab/physics/liquid/whitewater";

export interface LiquidPathTraceSettings {
  /** Lens radius (m; 0 = pinhole) and the distance in focus (m). */
  aperture: number;
  focus: number;
  /** Diffuse bounces and foam scatterings per path (interfaces don't count; see `interfaces`). */
  bounces: number;
  /** Interfaces (liquid surface, the sea's) a path may cross or reflect off. */
  interfaces: number;
  /** A sample's radiance is clamped to this (fireflies); 0 = no clamp. */
  clamp: number;
  /** Shutter open, as a share of the frame interval (0.5 = 180 degrees; 0 = no motion blur). */
  shutter: number;
  /** Firefly filter: a pixel is clamped to this multiple of its brightest neighbour (0 = off). */
  despeckle: number;
  /** Sunlight on a surface facing the sun, per unit of the look's sunColor. */
  sunScale: number;
  /** The sun disc's angular radius (degrees) as interface paths see it (the real sun: 0.27). */
  sunRadius: number;
  /** Water's index of refraction. */
  ior: number;
  /** The look's deep colour (in-scattered light along paths through the water), a multiple. */
  deep: number;
  /** Foam: extinction per unit of field.g per voxel, albedo and phase anisotropy. */
  foamDensity: number;
  foamAlbedo: number;
  foamG: number;
  /** Spray in the air (white water's air share, splatted per render voxel): extinction per unit of droplet
   * weight per voxel, albedo and phase anisotropy (droplets scatter forward). */
  sprayDensity: number;
  sprayAlbedo: number;
  sprayG: number;
  /** Least odds of reflecting at interfaces on the camera's own chain (more samples for the sky and
   * glints); the weights keep it unbiased. 0 = by Fresnel alone. */
  reflectShare: number;
  /** Sunlight on the floor and solids from the sun pass's caustic map (liquid/sunlight.ts: beam-traced
   * through the liquid, so caustics). Off: a straight shadow ray through the liquid's absorption, as on
   * meshes (shadows and colour, no caustics; for A/B). */
  caustics: boolean;
}

export const DEFAULT_LIQUID_PATH_TRACE: LiquidPathTraceSettings = {
  aperture: 0,
  focus: 3,
  bounces: 4,
  interfaces: 10,
  clamp: 30,
  shutter: 0.5,
  despeckle: 1.2,
  sunScale: 0.7 * Math.PI,
  sunRadius: 0.5,
  ior: 1.333,
  deep: 1,
  foamDensity: 0.9,
  foamAlbedo: 0.95,
  foamG: 0.3,
  sprayDensity: 1.5,
  sprayAlbedo: 0.97,
  sprayG: 0.6,
  reflectShare: 0.3,
  caustics: true,
};

const WG = 8;
/** Bindings after raymarchLibrary's 0-13. */
const MESH_BASE = 14;
/** Fixed-point scale of the spray accumulator (droplet weight per voxel). */
const SPRAY_SCALE = 1024;

/** Spray (white water in the air: whitewater.ts kinds, by their air share, fading over their last half
 * second) splatted trilinearly into a grid at the render field's resolution, and which of its 8x8x4
 * blocks hold any (the field's occupancy doesn't count spray: the raymarch draws it as sprites). */
function spraySplatSource(capacity: number, dims: readonly number[], blocks: readonly number[]): string {
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read> positions: array<vec4f>;
@group(0) @binding(1) var<storage, read> velocities: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> acc: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> occ: array<atomic<u32>>;
@group(0) @binding(4) var<uniform> voxel: vec4f;
const DIMS = vec3i(${dims[0]}, ${dims[1]}, ${dims[2]});
const BLOCKS = vec3i(${blocks[0]}, ${blocks[1]}, ${blocks[2]});
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let id = gid.x + gid.y * nwg.x * 64u;
  if (id >= ${capacity}u) { return; }
  let p = positions[id];
  if (p.w <= 0.0) { return; }
  let air = clamp(fract(velocities[id].w) / ${AIR_SCALE.toFixed(4)}, 0.0, 1.0);
  let w = air * clamp(p.w / 0.5, 0.0, 1.0);
  if (w < 0.01) { return; }
  let g = p.xyz / voxel.x - vec3f(0.5);
  let c0 = vec3i(floor(g));
  let f = g - vec3f(c0);
  for (var k = 0; k < 8; k = k + 1) {
    let o = vec3i(k & 1, (k >> 1) & 1, (k >> 2) & 1);
    let c = c0 + o;
    if (any(c < vec3i(0)) || any(c >= DIMS)) { continue; }
    let tw = select(1.0 - f, f, vec3<bool>(o == vec3i(1)));
    let v = u32(w * tw.x * tw.y * tw.z * ${SPRAY_SCALE}.0 + 0.5);
    if (v == 0u) { continue; }
    atomicAdd(&acc[u32(c.x + DIMS.x * (c.y + DIMS.y * c.z))], v);
    let b = c / vec3i(8, 8, 4);
    atomicOr(&occ[u32(b.x + BLOCKS.x * (b.y + BLOCKS.y * b.z))], 1u);
  }
}`;
}

function sprayResolveSource(dims: readonly number[]): string {
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read> acc: array<u32>;
@group(0) @binding(1) var out: texture_storage_3d<rgba16float, write>;
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) g: vec3u) {
  if (any(g >= vec3u(${dims[0]}u, ${dims[1]}u, ${dims[2]}u))) { return; }
  let v = f32(acc[g.x + ${dims[0]}u * (g.y + ${dims[1]}u * g.z)]) / ${SPRAY_SCALE}.0;
  textureStore(out, g, vec4f(v, 0.0, 0.0, 0.0));
}`;
}

/** The spray grid for one frame (see spraySplatSource). */
class SprayGrid {
  readonly texture: GPUTexture;
  readonly occupancy: GPUBuffer;
  private readonly acc: GPUBuffer | null = null;
  private readonly splat: { pipeline: GPUComputePipeline; group: GPUBindGroup } | null = null;
  private readonly resolve: { pipeline: GPUComputePipeline; group: GPUBindGroup } | null = null;
  private readonly dims: number[];
  private readonly capacity: number;
  constructor(device: GPUDevice, inp: ReturnType<LiquidRenderer["pathTraceInputs"]>) {
    const ww = inp.whitewater;
    this.dims = ww ? [...inp.renderDims] : [1, 1, 1];
    this.capacity = ww?.capacity ?? 0;
    const blocks = [Math.ceil(this.dims[0]! / 8), Math.ceil(this.dims[1]! / 8), Math.ceil(this.dims[2]! / 4)];
    this.texture = device.createTexture({ size: this.dims, dimension: "3d", format: "rgba16float", usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING, label: "path trace spray" });
    this.occupancy = device.createBuffer({ size: Math.max(blocks[0]! * blocks[1]! * blocks[2]! * 4, 16), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label: "path trace spray blocks" });
    if (!ww) return;
    const n = this.dims[0]! * this.dims[1]! * this.dims[2]!;
    this.acc = device.createBuffer({ size: n * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label: "path trace spray splat" });
    const voxel = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(voxel, 0, new Float32Array([inp.voxel, 0, 0, 0]));
    const sp = device.createComputePipeline({ layout: "auto", compute: { module: device.createShaderModule({ code: spraySplatSource(this.capacity, this.dims, blocks), label: "spray splat" }), entryPoint: "main" } });
    this.splat = { pipeline: sp, group: device.createBindGroup({ layout: sp.getBindGroupLayout(0), entries: [ww.positions, ww.velocities, this.acc, this.occupancy, voxel].map((buffer, binding) => ({ binding, resource: { buffer } })) }) };
    const rp = device.createComputePipeline({ layout: "auto", compute: { module: device.createShaderModule({ code: sprayResolveSource(this.dims), label: "spray resolve" }), entryPoint: "main" } });
    this.resolve = { pipeline: rp, group: device.createBindGroup({ layout: rp.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: this.acc } }, { binding: 1, resource: this.texture.createView() }] }) };
  }
  /** This frame's spray (none when the white water isn't live). */
  encode(encoder: GPUCommandEncoder, active: boolean): void {
    encoder.clearBuffer(this.occupancy);
    if (!this.acc || !this.splat || !this.resolve) return;
    encoder.clearBuffer(this.acc);
    const pass = encoder.beginComputePass({ label: "path trace spray" });
    if (active) {
      pass.setPipeline(this.splat.pipeline);
      pass.setBindGroup(0, this.splat.group);
      const g = Math.ceil(this.capacity / 64);
      pass.dispatchWorkgroups(Math.min(g, 32768), Math.ceil(g / 32768));
    }
    pass.setPipeline(this.resolve.pipeline);
    pass.setBindGroup(0, this.resolve.group);
    pass.dispatchWorkgroups(Math.ceil(this.dims[0]! / 4), Math.ceil(this.dims[1]! / 4), Math.ceil(this.dims[2]! / 4));
    pass.end();
  }
}

type LibraryArgs = ReturnType<LiquidRenderer["pathTraceInputs"]>["library"];

function traceSource(lib: LibraryArgs): string {
  const hasSolids = lib[0] !== null;
  return `${raymarchLibrary(...lib)}
${meshWgsl(MESH_BASE)}
${DIELECTRIC_WGSL}
struct Pt {
  lens: vec4f,   // aperture (m), focus (m), bounces, sample index
  misc: vec4f,   // width, height, seed, clamp
  sun: vec4f,    // sun scale, cos of the sun disc's radius, shutter (simulated s open), interfaces
  water: vec4f,  // IOR, deep gain, foam density (per field.g per voxel), foam albedo
  extra: vec4f,  // foam phase g, reflect share, write features, -
  spray: vec4f,  // spray density (per droplet weight per voxel), albedo, phase g, caustic map on
}
@group(0) @binding(17) var<uniform> P: Pt;
@group(0) @binding(18) var<storage, read_write> accum: array<vec4f>;
@group(0) @binding(19) var<storage, read_write> feat: array<vec4f>;
// spray in the air (SprayGrid): droplet weight per render voxel, and which 8x8x4 blocks hold any
@group(0) @binding(20) var sprayTex: texture_3d<f32>;
@group(0) @binding(21) var<storage, read> sprayOcc: array<u32>;

// PCG (Jarzynski & Olano 2020)
var<private> rng: u32;
fn pcg(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
fn rand() -> f32 { rng = pcg(rng); return f32(rng >> 8u) / 16777216.0; }

// shutter motion blur: this path's moment, blurT simulated seconds from the frame's; the field there is
// the frame's carried back along the flow
var<private> blurT: f32;
fn flowAt(p: vec3f) -> vec3f { return textureSampleLevel(flow, fieldSampler, p / view.domain, 0.0).xyz; }
fn warp(p: vec3f) -> vec3f {
  if (P.sun.z <= 0.0) { return p; }
  return p - flowAt(p) * blurT;
}
fn fieldPt(p: vec3f) -> vec4f { return fieldAt(warp(p)); }
fn densityPt(p: vec3f) -> f32 { return fieldPt(p).r; }
// the liquid's normal (out of it): central differences two voxels apart, as surfaceNormal
fn normalPt(p: vec3f) -> vec3f {
  let e = view.voxel * 2.0;
  let g = -vec3f(
    densityPt(p + vec3f(e, 0.0, 0.0)) - densityPt(p - vec3f(e, 0.0, 0.0)),
    densityPt(p + vec3f(0.0, e, 0.0)) - densityPt(p - vec3f(0.0, e, 0.0)),
    densityPt(p + vec3f(0.0, 0.0, e)) - densityPt(p - vec3f(0.0, 0.0, e)),
  );
  return select(vec3f(0.0, 1.0, 0.0), normalize(g), dot(g, g) > 1e-12);
}
fn sprayPt(p: vec3f) -> f32 { return textureSampleLevel(sprayTex, fieldSampler, warp(p) / view.domain, 0.0).r; }
// emptySkip over the field's blocks and the spray's
fn skipPt(p: vec3f, rd: vec3f) -> f32 {
  let s = emptySkip(p, rd);
  if (s <= 0.0) { return 0.0; }
  let counts = (vec3i(round(view.domain / view.voxel)) + vec3i(7, 7, 3)) / vec3i(8, 8, 4);
  let b = vec3i(floor(p / (view.voxel * OCC_BLOCK)));
  if (any(b < vec3i(0)) || any(b >= counts)) { return s; }
  if (sprayOcc[u32(b.x + counts.x * (b.y + counts.y * b.z))] != 0u) { return 0.0; }
  return s;
}
fn inFootprint(p: vec3f) -> bool { return all(p.xz >= vec2f(0.0)) && all(p.xz <= view.domain.xz); }

// Along ro + t rd from tStart to tMax, through the tank: the first crossing of the liquid's surface
// (from inside or out, as 'inside' says the path is now), or a scattering in the foam. Returns
// (t, event): 0 nothing before tMax (t = tMax), 1 a crossing, 2 a foam scattering, 3 a crossing at the
// very first sample on entering the tank (liquid against its side: the side is the interface), 4 out of
// the tank's far side at t, before tMax, 7 a spray scattering.
fn marchField(ro: vec3f, rd: vec3f, tStart: f32, tMax: f32, inside: bool) -> vec2f {
  let box = boxHit(ro, rd, vec3f(0.0), view.domain);
  let t1 = min(box.y, tMax);
  let t0 = max(box.x, tStart);
  if (t0 >= t1) { return vec2f(tMax, 0.0); }
  let ds = view.voxel * select(0.8, 1.25, inside);
  let tgt = -log(1.0 - rand());
  var tau = 0.0;
  var t = t0;
  var prev = t;
  var empty = !inside;
  var first = box.x > tStart;
  for (var i = 0; i < 8192; i = i + 1) {
    if (t > t1) { break; }
    if (empty) {
      let skip = skipPt(ro + rd * t, rd);
      if (skip > 0.0) { t = t + skip; prev = t; first = false; continue; }
    }
    let s = fieldPt(ro + rd * t);
    let sp = sprayPt(ro + rd * t);
    empty = s.r == 0.0 && s.g == 0.0 && sp == 0.0;
    if ((s.r >= view.iso) != inside) {
      if (first) { return vec2f(t, 3.0); }
      var a = prev;
      var b = t;
      for (var j = 0; j < 7; j = j + 1) {
        let m = 0.5 * (a + b);
        if ((densityPt(ro + rd * m) >= view.iso) != inside) { b = m; } else { a = m; }
      }
      return vec2f(b, 1.0);
    }
    first = false;
    let sigF = s.g * P.water.z / view.voxel;
    let sigS = sp * P.spray.x / view.voxel;
    let sig = sigF + sigS;
    if (sig > 0.0) {
      tau = tau + sig * ds;
      if (tau >= tgt) { return vec2f(max(t - (tau - tgt) / sig, prev), select(7.0, 2.0, rand() * sig < sigF)); }
    }
    prev = t;
    t = t + ds;
  }
  if (box.y < tMax) { return vec2f(box.y, 4.0); }
  return vec2f(tMax, 0.0);
}

// Sunlight reaching p along a straight line (no refraction): through the liquid's absorption and both
// its surfaces' Fresnel losses at the sun's angle, the foam, the solids and the meshes. For surfaces the
// sun pass doesn't know (meshes, foam): no caustics, but shadows and the water's colour.
fn sunTransmit(p: vec3f) -> vec3f {
  let l = view.lightDir;
  if (meshOccluded(p, l, 1e30)) { return vec3f(0.0); }
  var T = vec3f(solidShadow(p, l));
  let box = boxHit(p, l, vec3f(0.0), view.domain);
  if (box.x < box.y) {
    let ds = view.voxel * 2.0;
    var t = box.x + ds * rand();
    var wet = 0.0;
    var tau = 0.0;
    var crossings = 0.0;
    var was = densityPt(p + l * t) >= view.iso;
    for (var i = 0; i < 2048; i = i + 1) {
      if (t > box.y) { break; }
      let skip = skipPt(p + l * t, l);
      if (skip > 0.0) { t = t + skip; if (was) { crossings = crossings + 1.0; was = false; } continue; }
      let s = fieldPt(p + l * t);
      let isIn = s.r >= view.iso;
      if (isIn != was) { crossings = crossings + 1.0; was = isIn; }
      if (isIn) { wet = wet + ds; }
      tau = tau + (s.g * P.water.z + sprayPt(p + l * t) * P.spray.x) / view.voxel * ds;
      if (tau > 8.0) { return vec3f(0.0); }
      t = t + ds;
    }
    if (was) { crossings = crossings + 1.0; }
    let F = fresnel(clamp(l.y, 0.0, 1.0), 1.0 / P.water.x);
    T = T * exp(-wet * view.absorption - tau) * pow(1.0 - F, crossings);
  }
  // the open sea over p
  if (view.seaOn > 0.5 && !inFootprint(p)) {
    let h = seaHeightNow(p);
    if (p.y < h) { T = T * openSun(p); }
  }
  return T;
}

// The open sea's surface along the ray, outside the tank's footprint (inside it the field is the sea),
// up to tMax, or -1: a march on the height above the surface, by a share of it (the swell's slopes are
// gentle), bisected where it changes sign. (The raymarch's seaSurface is a fixed-point iteration built
// for camera rays coming down onto the sea; from a wave's own surface, along reflections near grazing,
// it can settle on a crossing that isn't there.)
fn seaMarch(ro: vec3f, rd: vec3f, tMax: f32) -> f32 {
  if (view.seaOn < 0.5) { return -1.0; }
  let reach = SWELL_REACH + WAKE_REACH + abs(edgeOffset()) + 0.02;
  var t0 = 0.0;
  var t1 = tMax;
  if (abs(rd.y) > 1e-6) {
    let ta = (view.seaLevel - reach - ro.y) / rd.y;
    let tb = (view.seaLevel + reach - ro.y) / rd.y;
    t0 = max(t0, min(ta, tb));
    t1 = min(t1, max(ta, tb));
  } else if (abs(ro.y - view.seaLevel) > reach) { return -1.0; }
  if (t0 >= t1) { return -1.0; }
  var t = t0;
  var q = ro + rd * t;
  var f = q.y - seaHeightNow(q);
  let below = f < 0.0;
  var prev = t;
  for (var i = 0; i < 256; i = i + 1) {
    if ((f < 0.0) != below) {
      var a = prev;
      var b = t;
      for (var j = 0; j < 8; j = j + 1) {
        let m = 0.5 * (a + b);
        let qm = ro + rd * m;
        if (((qm.y - seaHeightNow(qm)) < 0.0) != below) { b = m; } else { a = m; }
      }
      if (!inFootprint(ro + rd * b)) { return b; }
      // (in the footprint: the field's; carry on beyond it)
      t = max(b, boxHit(ro + rd * b, rd, vec3f(0.0, -1e3, 0.0), vec3f(view.domain.x, 1e3, view.domain.z)).y + b) + 1e-3;
      prev = t;
      q = ro + rd * t;
      f = q.y - seaHeightNow(q);
      if ((f < 0.0) != below) { return -1.0; }
      continue;
    }
    if (t >= t1) { break; }
    prev = t;
    t = min(t + max(abs(f) * 0.9 / (abs(rd.y) + 0.35), 1e-3 + 2e-4 * t), t1);
    q = ro + rd * t;
    f = q.y - seaHeightNow(q);
  }
  // (out of steps, still heading for it from above at a grazing angle: call it met there)
  if (!below && rd.y < 0.0 && t < t1 && t < tMax && !inFootprint(q)) { return t; }
  return -1.0;
}

fn phaseHG(c: f32, g: f32) -> f32 {
  let d = 1.0 + g * g - 2.0 * g * c;
  return (1.0 - g * g) / (12.566371 * d * sqrt(d));
}
fn sampleHGDir(w: vec3f, g: f32) -> vec3f {
  let u = rand();
  var c: f32;
  if (abs(g) < 1e-3) { c = 1.0 - 2.0 * u; }
  else { let s = (1.0 - g * g) / (1.0 - g + 2.0 * g * u); c = (1.0 + g * g - s * s) / (2.0 * g); }
  let sn = sqrt(max(1.0 - c * c, 0.0));
  let phi = 6.2831853 * rand();
  let a = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(w.x) > 0.9);
  let t = normalize(cross(w, a));
  let b = cross(w, t);
  return normalize(t * (sn * cos(phi)) + b * (sn * sin(phi)) + w * c);
}
fn cosineAbout(n: vec3f) -> vec3f {
  let r = sqrt(rand());
  let phi = 6.2831853 * rand();
  let ta = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), abs(n.x) > 0.9);
  let tx = normalize(cross(n, ta));
  let tz = cross(tx, n);
  return normalize(tx * (r * cos(phi)) + n * sqrt(max(1.0 - r * r, 0.0)) + tz * (r * sin(phi)));
}
fn gauss() -> f32 { return sqrt(-2.0 * log(max(rand(), 1e-7))) * cos(6.2831853 * rand()); }

// the sky as a path sees it: with the sun's disc only for a path of interfaces alone (see the top)
fn skyPt(rd: vec3f, specular: bool) -> vec3f {
  var c = skyDome(rd);
  if (specular && dot(rd, view.lightDir) > P.sun.y) { c = c + view.sunColor * P.sun.x / (6.2831853 * (1.0 - P.sun.y)); }
  return c;
}

${hasSolids ? `fn solidAlbedoAt(p: vec3f, n: vec3f, t: f32) -> vec3f { return solidAlbedo(materialOf(sceneMaterial(p)), p, n, t) * (1.0 - 0.45 * wetness(p, n)); }
fn solidNormalAt(p: vec3f) -> vec3f { return solidGradient(p); }` : `fn solidAlbedoAt(p: vec3f, n: vec3f, t: f32) -> vec3f { return vec3f(0.5); }
fn solidNormalAt(p: vec3f) -> vec3f { return vec3f(0.0, 1.0, 0.0); }`}

@compute @workgroup_size(${WG}, ${WG})
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let W = u32(P.misc.x);
  let H = u32(P.misc.y);
  if (gid.x >= W || gid.y >= H) { return; }
  rng = pcg(gid.x + W * gid.y + pcg(u32(P.lens.w) * 9781u + u32(P.misc.z)));
  blurT = (rand() - 0.5) * P.sun.z;

  // camera ray through the jittered pixel, then the thin lens
  let ndc = vec2f((f32(gid.x) + rand()) / f32(W) * 2.0 - 1.0, 1.0 - (f32(gid.y) + rand()) / f32(H) * 2.0);
  let eye = view.cameraPos;
  let mid = view.invViewProj * vec4f(ndc, 0.5, 1.0);
  var rd = normalize(mid.xyz / mid.w - eye);
  let c0 = view.invViewProj * vec4f(0.0, 0.0, 0.5, 1.0);
  let fwd = normalize(c0.xyz / c0.w - eye);
  var ro = eye;
  if (P.lens.x > 0.0) {
    let right = normalize(cross(fwd, vec3f(0.0, 1.0, 0.0)));
    let up = cross(right, fwd);
    let focal = eye + rd * (P.lens.y / dot(rd, fwd));
    let r = sqrt(rand()) * P.lens.x;
    let phi = 6.2831853 * rand();
    ro = eye + (right * cos(phi) + up * sin(phi)) * r;
    rd = normalize(focal - ro);
  }
  let camO = ro;
  let camD = rd;

  let sunE = view.sunColor * P.sun.x;
  let ior = P.water.x;
  var inWater = false;
  if (all(ro > vec3f(0.0)) && all(ro < view.domain)) { inWater = densityPt(ro) >= view.iso; }
  else if (view.seaOn > 0.5 && ro.y < seaHeightNow(ro)) { inWater = true; }
  var L = vec3f(0.0);
  var thr = vec3f(1.0);
  var specular = true;
  var tStart = 0.0;
  var travelled = 0.0;
  // denoiser features: the first surface the camera ray meets (its normal, depth and velocity), and the
  // albedo of the first diffuse thing along the camera's chain of interfaces, tinted by the water there
  let fOn = P.extra.z > 0.5;
  var fAlb = vec3f(0.0);
  var fNrm = vec3f(0.0);
  var fVel = vec3f(0.0);
  var fDepth = 1e4;
  var fFirst = true;
  var fAlbDone = false;
  var tint = vec3f(1.0);
  var tFirst = 1e30;
  var bounces = 0;
  var interfaces = 0;
  for (var it = 0; it < 64; it = it + 1) {
    // what is opaque along the ray: the floor (none under a bottomless sea), the solids, meshes, the boat
    var tOpq = 1e30;
    var kind = 0u;
    if (!ABYSS && rd.y < -1e-6 && ro.y > 0.0) { tOpq = -ro.y / rd.y; kind = 1u; }
    let ts = traceSolid(ro, rd, tOpq);
    if (ts >= 0.0) { tOpq = ts; kind = 2u; }
    let tm = meshHit(ro, rd, tOpq);
    if (tm < tOpq) { tOpq = tm; kind = 3u; }
    let tb = boatHit(ro, rd);
    if (tb >= 0.0 && tb < tOpq) { tOpq = tb; kind = 4u; }
    // the open sea's surface, outside the tank's footprint
    let tSea = seaMarch(ro, rd, tOpq);
    let tLim = select(tOpq, tSea, tSea >= 0.0);
    // the liquid in the tank and its foam
    let m = marchField(ro, rd, tStart, tLim, inWater);
    var t = m.x;
    var ev = u32(m.y);
    var wallN = vec3f(0.0);
    if (ev == 4u) {
      // the path left the tank first
      if (inWater) {
        let n = boxExitNormal(ro + rd * (t - view.voxel), rd);
        if ((view.seaOn > 0.5 && n.y == 0.0) || (ABYSS && n.y < -0.5)) {
          // out of its side into the open sea (or down into the abyss): still in the water
          let T = exp(-t * view.absorption);
          L = L + thr * (1.0 - T) * view.deep * P.water.y;
          thr = thr * T;
          tint = tint * T;
          ro = ro + rd * (t + 1e-3);
          travelled = travelled + t;
          tStart = 0.0;
          continue;
        }
        // through the tank's glass wall: water to air (a thin pane changes nothing in between)
        ev = 5u;
        wallN = n;
      } else {
        ev = 0u;
      }
    }
    if (ev == 0u) { t = tLim; }
    if (ev == 0u && tSea >= 0.0) { ev = 6u; }
    // through the medium to t
    if (inWater) {
      if (t >= 1e29) {
        // down into the water for good
        L = L + thr * view.deep * P.water.y;
        break;
      }
      let T = exp(-t * view.absorption);
      L = L + thr * (1.0 - T) * view.deep * P.water.y;
      thr = thr * T;
      tint = tint * T;
    } else if (it == 0 && t < 1e29) {
      // the camera ray's haze over the ground, towards the sky behind
      let fogT = exp(-t * view.fog);
      L = L + thr * (1.0 - fogT) * skyDome(rd);
      thr = thr * fogT;
    }
    let p = ro + rd * t;
    if (fFirst && t < 1e29) { tFirst = travelled + t; fDepth = travelled + t; }
    travelled = travelled + t;
    tStart = 0.0;

    if (ev == 2u || ev == 7u) {
      // white water: scatter (foam and bubbles in the field, or spray in the air)
      let alb = select(P.water.w, P.spray.y, ev == 7u);
      let gph = select(P.extra.x, P.spray.z, ev == 7u);
      if (!fAlbDone) { fAlb = tint * alb; fAlbDone = true; if (fFirst) { fNrm = vec3f(0.0); fVel = flowAt(p); fFirst = false; } }
      thr = thr * alb;
      L = L + thr * sunE * phaseHG(dot(rd, view.lightDir), gph) * sunTransmit(p);
      ro = p;
      rd = sampleHGDir(rd, gph);
      specular = false;
      bounces = bounces + 1;
    } else if (ev == 1u || ev == 3u || ev == 5u || ev == 6u) {
      // an interface
      var n: vec3f;
      if (ev == 1u) { n = normalPt(p); }
      else if (ev == 3u) {
        n = boxEntryNormal(ro, rd);
        if (view.seaOn > 0.5 && n.y == 0.0) { n = seaNormal(p, rd, travelled).xyz; }
      }
      else if (ev == 5u) { n = wallN; }
      else {
        let sn = seaNormal(p, rd, travelled);
        let sd = sqrt(max(sn.w, 0.0));
        n = normalize(sn.xyz + vec3f(gauss() * sd, 0.0, gauss() * sd));
      }
      if (fFirst) { fNrm = n; fVel = select(vec3f(0.0), flowAt(p), ev != 6u); fFirst = false; }
      let e = dielectricEvent(rd, n, inWater, ior, select(0.0, P.extra.y, specular), rand());
      thr = thr * e.weight;
      rd = e.dir;
      if (e.crossed) { inWater = !inWater; }
      ro = p;
      // (the next march starts clear of this interface)
      tStart = view.voxel * 0.75;
      if (ev == 5u || ev == 6u) { ro = p + rd * 1e-3; tStart = 0.0; }
      interfaces = interfaces + 1;
      if (interfaces > i32(P.sun.w)) {
        L = L + thr * select(skyDome(rd), view.deep * P.water.y, inWater);
        break;
      }
    } else if (kind != 0u && t < 1e29) {
      // an opaque surface
      var n = vec3f(0.0, 1.0, 0.0);
      var alb = vec3f(0.5);
      var viaSunPass = P.spray.w > 0.5;
      if (kind == 1u) { alb = floorColor(p, travelled); }
      else if (kind == 2u) { n = solidNormalAt(p); alb = solidAlbedoAt(p, n, travelled); }
      else if (kind == 4u) {
        n = boatNormal(p);
        alb = select(vec3f(0.85, 0.84, 0.8), vec3f(0.12, 0.16, 0.22), p.y - view.seaLevel < 0.15);
        viaSunPass = false;
      }
      if (dot(n, rd) > 0.0) { n = -n; }
      if (kind == 3u) {
        // a mesh: its material and BRDF (pathtrace/mesh.ts)
        let sf = meshSurface(p, rd);
        if (fFirst) { fNrm = sf.n; fVel = meshVelocity(p); fFirst = false; }
        if (!fAlbDone) { fAlb = tint * sf.alb; fAlbDone = true; }
        let wo = -rd;
        let x = p + sf.ng * 2e-3;
        let fs = brdfCos(sf, wo, view.lightDir);
        if (any(fs > vec3f(0.0))) { L = L + thr * fs * sunE * sunTransmit(x); }
        let wi = brdfSample(sf, wo);
        let pdf = brdfPdf(sf, wo, wi);
        if (pdf <= 1e-6 || dot(wi, sf.ng) <= 0.0) { break; }
        thr = thr * brdfCos(sf, wo, wi) / pdf;
        ro = x;
        rd = wi;
      } else {
        if (fFirst) { fNrm = n; fFirst = false; }
        if (!fAlbDone) { fAlb = tint * alb; fAlbDone = true; }
        let x = p + n * 1e-3;
        let cosL = dot(n, view.lightDir);
        if (cosL > 0.0) {
          // the sun: through the sun pass (the liquid's caustics and shadows) on the floor and the solids
          var E = vec3f(0.0);
          if (viaSunPass) { E = sunAt(p, n) * solidShadow(x, view.lightDir) * select(1.0, 0.0, meshOccluded(x, view.lightDir, 1e30)); }
          else { E = cosL * sunTransmit(x); }
          L = L + thr * alb * 0.31830989 * sunE * E;
        }
        thr = thr * alb;
        ro = x;
        rd = cosineAbout(n);
      }
      specular = false;
      bounces = bounces + 1;
    } else {
      // nothing: the sky (or, in the water, the water's own colour)
      fAlbDone = true;
      fFirst = false;
      L = L + thr * select(skyPt(rd, specular), view.deep * P.water.y, inWater);
      break;
    }
    if (bounces > i32(P.lens.z)) { break; }
    if (bounces >= 2) {
      let q = clamp(max(thr.r, max(thr.g, thr.b)), 0.05, 1.0);
      if (rand() > q) { break; }
      thr = thr / q;
    }
  }
  // a tank's glass walls in front of the first thing the camera ray met
  if (view.glassCount > 0u) {
    let walls = glassWalls(camO, camD, tFirst);
    L = L * walls.transmit + walls.reflected;
  }
  if (P.misc.w > 0.0) {
    let mx = max(L.r, max(L.g, L.b));
    if (mx > P.misc.w) { L = L * (P.misc.w / mx); }
  }
  let i = gid.x + W * gid.y;
  accum[i] = accum[i] + vec4f(L, 1.0);
  if (fOn) {
    // the fire tracer's layout (fire.ts readFeatures): no emission, no gas opacity
    let lw = vec3f(0.2126, 0.7152, 0.0722);
    let ls = dot(L, lw);
    let j = 4u * i;
    feat[j] = feat[j] + vec4f(0.0, 0.0, 0.0, ls * ls);
    feat[j + 1u] = feat[j + 1u] + vec4f(fAlb, 0.0);
    feat[j + 2u] = feat[j + 2u] + vec4f(fNrm, fDepth);
    feat[j + 3u] = feat[j + 3u] + vec4f(fVel, 0.0);
  }
}`;
}

/** A path-traced liquid frame: LiquidRenderer's per-frame passes (preparePathTrace), then `samples`
 * passes of one sample per pixel accumulated, then resolved into an rgba16float target (HdrPost.hdrView). */
export class LiquidPathTracer {
  readonly settings: LiquidPathTraceSettings = structuredClone(DEFAULT_LIQUID_PATH_TRACE);
  /** Write the denoiser's features (fire.ts FEATURE_CHANNELS); takes effect at the next render. */
  features = false;
  private readonly trace: GPUComputePipeline;
  private readonly resolvePipe: GPURenderPipeline;
  private readonly uniform: GPUBuffer;
  private readonly resolveSize: GPUBuffer;
  private readonly meshBuf: MeshBuffers;
  private accum: GPUBuffer | null = null;
  private feat: GPUBuffer | null = null;
  private featOn = false;
  private featPipe: GPUComputePipeline | null = null;
  private featSize: GPUBuffer | null = null;
  private group: GPUBindGroup | null = null;
  private resolveGroup: GPUBindGroup | null = null;
  private width = 0;
  private height = 0;
  private readonly spray: SprayGrid;

  constructor(private readonly device: GPUDevice, private readonly renderer: LiquidRenderer) {
    this.spray = new SprayGrid(device, renderer.pathTraceInputs());
    const code = traceSource(renderer.pathTraceInputs().library);
    const module = device.createShaderModule({ code, label: "liquid path trace" });
    this.trace = device.createComputePipeline({ layout: "auto", compute: { module, entryPoint: "main" }, label: "liquid path trace" });
    const rmod = device.createShaderModule({ code: RESOLVE, label: "liquid path trace resolve" });
    this.resolvePipe = device.createRenderPipeline({
      layout: "auto",
      vertex: { module: rmod, entryPoint: "vs" },
      fragment: { module: rmod, entryPoint: "fs", targets: [{ format: "rgba16float" }] },
      primitive: { topology: "triangle-list" },
      label: "liquid path trace resolve",
    });
    this.uniform = device.createBuffer({ size: 96, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: "liquid path trace" });
    this.resolveSize = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.meshBuf = new MeshBuffers(device);
  }

  /** The trace shader's compile errors for this renderer's scene (none: []). */
  static async checkShader(device: GPUDevice, renderer: LiquidRenderer): Promise<string[]> {
    const info = await device.createShaderModule({ code: traceSource(renderer.pathTraceInputs().library) }).getCompilationInfo();
    return info.messages.filter((m) => m.type === "error").map((m) => `liquid path trace:${m.lineNum}:${m.linePos} ${m.message}`);
  }

  /** Meshes in the scene (pathtrace/mesh.ts placements, world metres: the tank runs from 0 to its size). */
  setMeshes(placed: Placed[]): void {
    if (this.meshBuf.upload(MeshScene.assemble(placed))) this.group = null;
  }

  /** Renders one frame into `target` (rgba16float, width x height): `samples` samples per pixel.
   * `frameInterval`: simulated seconds between this frame and the next (the shutter's scale). */
  async render(target: GPUTextureView, width: number, height: number, viewProj: Mat4, eye: readonly number[], samples: number, seed = 0, frameInterval = 0): Promise<void> {
    const d = this.device;
    if (width !== this.width || height !== this.height) {
      this.accum?.destroy();
      this.accum = d.createBuffer({ size: width * height * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, label: "liquid path trace accum" });
      [this.width, this.height] = [width, height];
      this.feat?.destroy();
      this.feat = null;
      this.group = null;
      this.resolveGroup = null;
    }
    let enc = d.createCommandEncoder();
    this.renderer.preparePathTrace(enc, viewProj, eye, width, height);
    this.spray.encode(enc, this.renderer.pathTraceInputs().whitewaterActive);
    enc.clearBuffer(this.accum!);
    if (!this.feat || this.featOn !== this.features) {
      this.feat?.destroy();
      this.feat = d.createBuffer({ size: this.features ? width * height * 64 : 64, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST, label: "liquid path trace features" });
      this.featOn = this.features;
      this.group = null;
    }
    if (this.features) enc.clearBuffer(this.feat);
    d.queue.submit([enc.finish()]);

    if (!this.group) {
      const inp = this.renderer.pathTraceInputs();
      const entries: GPUBindGroupEntry[] = [
        { binding: 0, resource: { buffer: inp.view } },
        { binding: 1, resource: inp.field.createView() },
        { binding: 2, resource: inp.sampler },
        { binding: 3, resource: { buffer: inp.glass } },
        { binding: 4, resource: inp.floorLight.createView() },
        { binding: 5, resource: { buffer: inp.occupancy } },
        { binding: 6, resource: inp.flow.createView() },
        { binding: 7, resource: { buffer: inp.seaEdge } },
      ];
      if (inp.ocean) {
        entries.push(
          { binding: 8, resource: inp.ocean.detail.createView({ dimension: "2d-array" }) },
          { binding: 9, resource: inp.ocean.sampler },
          { binding: 10, resource: inp.ocean.swellMap.createView() },
        );
      }
      if (inp.wakes) {
        entries.push(
          { binding: 11, resource: inp.wakes.texture.createView({ dimension: "2d-array" }) },
          { binding: 12, resource: inp.wakes.sampler },
          { binding: 13, resource: { buffer: inp.wakes.view } },
        );
      }
      entries.push(
        { binding: MESH_BASE, resource: { buffer: this.meshBuf.nodes } },
        { binding: MESH_BASE + 1, resource: { buffer: this.meshBuf.tris } },
        { binding: MESH_BASE + 2, resource: { buffer: this.meshBuf.inst } },
        { binding: 17, resource: { buffer: this.uniform } },
        { binding: 18, resource: { buffer: this.accum! } },
        { binding: 19, resource: { buffer: this.feat } },
        { binding: 20, resource: this.spray.texture.createView() },
        { binding: 21, resource: { buffer: this.spray.occupancy } },
      );
      this.group = d.createBindGroup({ layout: this.trace.getBindGroupLayout(0), entries, label: "liquid path trace" });
    }
    const s = this.settings;
    const u = new Float32Array(24);
    u.set([s.aperture, s.focus, s.bounces, 0], 0);
    u.set([width, height, seed, s.clamp], 4);
    u.set([s.sunScale, Math.cos((s.sunRadius * Math.PI) / 180), s.shutter * frameInterval, s.interfaces], 8);
    u.set([s.ior, s.deep, s.foamDensity, s.foamAlbedo], 12);
    u.set([s.foamG, s.reflectShare, this.featOn ? 1 : 0, 0], 16);
    u.set([s.sprayDensity, s.sprayAlbedo, s.sprayG, s.caustics ? 1 : 0], 20);
    // one pass per submit (each with its own sample index), waiting every few so no queue runs long
    for (let k = 0; k < samples; k++) {
      u[3] = k;
      d.queue.writeBuffer(this.uniform, 0, u);
      enc = d.createCommandEncoder();
      const pass = enc.beginComputePass({ label: "liquid path trace" });
      pass.setPipeline(this.trace);
      pass.setBindGroup(0, this.group);
      pass.dispatchWorkgroups(Math.ceil(width / WG), Math.ceil(height / WG));
      pass.end();
      d.queue.submit([enc.finish()]);
      if (k % 4 === 3) await d.queue.onSubmittedWorkDone();
    }

    if (!this.resolveGroup) {
      this.resolveGroup = d.createBindGroup({ layout: this.resolvePipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: this.accum! } }, { binding: 1, resource: { buffer: this.resolveSize } }] });
    }
    d.queue.writeBuffer(this.resolveSize, 0, new Float32Array([width, height, s.despeckle, 0]));
    enc = d.createCommandEncoder();
    const rp = enc.beginRenderPass({ colorAttachments: [{ view: target, loadOp: "clear", storeOp: "store", clearValue: [0, 0, 0, 1] }] });
    rp.setPipeline(this.resolvePipe);
    rp.setBindGroup(0, this.resolveGroup);
    rp.draw(3);
    rp.end();
    d.queue.submit([enc.finish()]);
  }

  /** The last render's features as per-pixel means (fire.ts FEATURE_CHANNELS, for the denoiser) into `out`.
   * Needs `features` on. */
  encodeFeatures(encoder: GPUCommandEncoder, out: GPUBuffer): void {
    if (!this.featOn) throw new Error("encodeFeatures: render with features on");
    const d = this.device, n = this.width * this.height;
    if (!this.featPipe) {
      this.featPipe = d.createComputePipeline({ layout: "auto", compute: { module: d.createShaderModule({ code: RESOLVE_FEATURES, label: "liquid path trace features" }), entryPoint: "main" } });
      this.featSize = d.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    }
    d.queue.writeBuffer(this.featSize!, 0, new Uint32Array([this.width, this.height, 0, 0]));
    const group = d.createBindGroup({ layout: this.featPipe.getBindGroupLayout(0), entries: [this.accum!, this.feat!, out, this.featSize!].map((buffer, binding) => ({ binding, resource: { buffer } })) });
    const pass = encoder.beginComputePass({ label: "liquid path trace features" });
    pass.setPipeline(this.featPipe);
    pass.setBindGroup(0, group);
    const g = Math.ceil(n / 64);
    pass.dispatchWorkgroups(Math.min(g, 32768), Math.ceil(g / 32768));
    pass.end();
  }

  /** The last render's per-pixel sums (fire.ts readFeatures' layout). */
  async readFeatures(): Promise<{ width: number; height: number; beauty: Float32Array; features: Float32Array | null }> {
    const d = this.device, n = this.width * this.height;
    const fb = this.featOn ? n * 64 : 0;
    const read = d.createBuffer({ size: n * 16 + fb, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = d.createCommandEncoder();
    enc.copyBufferToBuffer(this.accum!, 0, read, 0, n * 16);
    if (fb) enc.copyBufferToBuffer(this.feat!, 0, read, n * 16, fb);
    d.queue.submit([enc.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const all = new Float32Array(read.getMappedRange().slice(0));
    read.unmap();
    read.destroy();
    return { width: this.width, height: this.height, beauty: all.subarray(0, n * 4), features: fb ? all.subarray(n * 4) : null };
  }

  destroy(): void {
    this.accum?.destroy();
    this.feat?.destroy();
    this.uniform.destroy();
    this.resolveSize.destroy();
  }
}
