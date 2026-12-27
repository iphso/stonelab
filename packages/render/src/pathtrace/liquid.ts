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
import { meshWgsl, MeshBuffers, MeshScene, type Placed, type PointLamp } from "./mesh.js";
import { RESOLVE, RESOLVE_FEATURES } from "./fire.js";
import { DIELECTRIC_WGSL } from "./dielectric.js";
import { AERATION_WGSL } from "./aeration.js";
import { AIR_SCALE } from "@stonelab/physics/liquid/whitewater";
import { prelude, type ShaderConfig } from "@stonelab/physics/liquid/shaders";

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
  /** Foam's weight outside the liquid (white water carried in the air with a sheet or a plume: a soft cloud
   * there, the tsunami's cotton) and once the density reaches the bulk's, under the surface's skin (bubbles:
   * a slight brightening of the water just under it, not a volume). 1, 1: foam wherever it lies, as before. */
  foamInAir: number;
  foamDeep: number;
  /** Spray inside the liquid (white water still taken for spray in a thin sheet the surface holds as water: a
   * breaking front's aerated water), a multiple of its density, and none of sprayFloor taken off there. 1: as
   * in the air (and the floor too), as before. */
  sprayInWater: number;
  /** Aeration: torn water full of air -- a breaking front is white for it, the solid flood behind dark. The
   * liquid's outer surface is diffuse white-brown (aerationAlbedo) instead of a dielectric with odds aeration (0-1)
   * where it is fast (aerationSpeed) and/or torn (pathtrace/aeration.ts): thin (the density along the inward
   * normal, two and four voxels in, under aerationThin: a sheet or rope) or a tight crest (aerationCrest).
   * (As a scattering medium inside, the silt took its light: it stayed dark.) 0: off (as before). */
  aeration: number;
  aerationAlbedo: number;
  aerationThin: number;
  /** ...or a crest: mean curvature times the voxel (2v/R on a ball of radius R) at which it is fully aerated,
   * from half of it. 0: thinness alone. */
  aerationCrest: number;
  /** Wet where the water has been (WetHistory): how far a surface the flood has touched darkens and turns
   * glossy, 0..1. A still from a cache needs every frame before it read for this (film.ts does). 0: off. */
  wetHistory: number;
  /** Multiple scattering in dense spray and white water beyond the path's bounces (the octave terms and the
   * sky's lift; the storm ship's look), 0..1. 1: in full; 0: single scattering along the path alone (the
   * tsunami's dark silt water keeps its shadowed sides). */
  multiScatter: number;
  /** ...and/or fast (the flow's speed, m/s, from which aeration eases in, full at 1.5x it): a bore's thrown front.
   * 0: by thinness alone; aerationThin >= 1: by speed alone. */
  aerationSpeed: number;
  /** Spray in the air (white water's air share, splatted per render voxel): extinction per unit of droplet
   * weight per voxel, albedo and phase anisotropy (droplets scatter forward). */
  sprayDensity: number;
  sprayAlbedo: number;
  sprayG: number;
  /** Silt in the water (a tsunami's is opaque with it): extinction per m on top of the look's absorption,
   * the colour it scatters at the surface (a radiance like the look's deep colour), and the depth (m) below
   * where a path entered the water over which that light falls by e. 0: clear water, as before. */
  murk: number;
  murkColor: [number, number, number];
  murkDepth: number;
  /** Sub-grid blobs as mist: a surface crossing whose density stays under iso x (1 + blobMist) for two voxels in
   * is taken as spray (its density x mistWeight as droplet weight), not as a drop a voxel across. 0: off. */
  blobMist: number;
  mistWeight: number;
  /** Droplet weight per voxel taken off the spray before it scatters: isolated droplets (soft specks in the
   * air) vanish, clouds of spray stay. 0: off. */
  sprayFloor: number;
  /** Torn water as spray: droplet weight per simulation particle of its spray share (the renderer's
   * anisotropy sprayBelow, which takes that share out of the surface). 0: none drawn. */
  loneSpray: number;
  /** Least odds of reflecting at interfaces on the camera's own chain (more samples for the sky and
   * glints); the weights keep it unbiased. 0 = by Fresnel alone. */
  reflectShare: number;
  /** Sunlight on the floor and solids from the sun pass's caustic map (liquid/sunlight.ts: beam-traced
   * through the liquid, so caustics). Off: a straight shadow ray through the liquid's absorption, as on
   * meshes (shadows and colour, no caustics; for A/B). */
  caustics: boolean;
  /** The open sea's detail (ocean.ts: the waves shorter than the simulation carries) on the
   * simulated water's surface too, as a multiple: 0 off (the default; the raymarch adds it near the
   * seam only), 1 the sea's own. A wind sea is rough at every scale the grid misses. */
  seaDetail: number;
  /** The open sea's foam (render-shaders seaFoam: a wind sea's whitecaps and streaks), as a multiple
   * of its coverage, on the open sea and the simulated water alike (0 off; scenes without wind have
   * none anyway): a diffuse white surface where it lies. */
  seaFoam: number;
  /** Spray broken up below the render voxel (0 off, 1 full): its density times a fine 3D noise
   * carried downwind, so it reads as clumps and streaks of droplets rather than a soft voxel haze. */
  sprayBreakup: number;
  /** The storm's air on camera rays (stormAir): mist's extinction per metre at the still level
   * (spindrift and rain haze, thinning upwards), and rain, a multiple of a heavy shower (0: none). */
  mist: number;
  rain: number;
  /** Foam lace (0 off, 1 full): foam's density remapped so it reads as structured white water -- solid where
   * the field's foam reaches foamSolid, and where it thins, kept only along a wind-streaked noise laceScale
   * metres across, at least laceMin dense there (strands read white), with dark water between; isolated specks
   * of foam vanish. */
  foamLace: number;
  foamSolid: number;
  laceScale: number;
  laceMin: number;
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
  foamInAir: 1,
  foamDeep: 1,
  sprayInWater: 1,
  aeration: 0,
  aerationAlbedo: 0.6,
  aerationThin: 0.75,
  aerationCrest: 0,
  wetHistory: 0,
  multiScatter: 1,
  aerationSpeed: 0,
  sprayDensity: 1.5,
  sprayAlbedo: 0.97,
  sprayG: 0.6,
  reflectShare: 0.3,
  murk: 0,
  murkColor: [0.1, 0.09, 0.065],
  murkDepth: 0.1,
  blobMist: 0,
  mistWeight: 0.5,
  sprayFloor: 0,
  loneSpray: 0,
  caustics: true,
  seaDetail: 0,
  seaFoam: 0,
  sprayBreakup: 0,
  foamLace: 0,
  foamSolid: 1,
  laceScale: 1.2,
  laceMin: 0.5,
  mist: 0,
  rain: 0,
};

const WG = 8;
/** Lamps the tracer takes (ShipSet.lampsAt: a ship's working floods and navigation lights). */
export const MAX_LAMPS = 12;
/** Bindings after raymarchLibrary's 0-13. */
const MESH_BASE = 14;
/** Fixed-point scale of the spray accumulator (droplet weight per voxel). */
const SPRAY_SCALE = 1024;
/** ...packed two voxels to a u32 (SprayLayout.packed): 16 bits each, so a voxel holds up to 511 droplets'
 * weight before it carries into its neighbour's half. */
const SPRAY_SCALE_PACKED = 128;
/** The spray accumulator's add: one u32 a voxel, or two voxels to a u32 (16 bits each). */
function sprayAccWgsl(packed: boolean): string {
  return packed
    ? `const ACC_SCALE: f32 = ${SPRAY_SCALE_PACKED}.0;
fn accAdd(i: u32, v: u32) { atomicAdd(&acc[i >> 1u], min(v, 65535u) << ((i & 1u) * 16u)); }`
    : `const ACC_SCALE: f32 = ${SPRAY_SCALE}.0;
fn accAdd(i: u32, v: u32) { atomicAdd(&acc[i], v); }`;
}

/** Spray (white water in the air: whitewater.ts kinds, by their air share, fading over their last half
 * second) splatted trilinearly into a grid at the render field's resolution, and which of its 8x8x4
 * blocks hold any (the field's occupancy doesn't count spray: the raymarch draws it as sprites). */
function spraySplatSource(capacity: number, dims: readonly number[], blocks: readonly number[], packed: boolean): string {
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read> positions: array<vec4f>;
@group(0) @binding(1) var<storage, read> velocities: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> acc: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> occ: array<atomic<u32>>;
@group(0) @binding(4) var<uniform> voxel: vec4f;
${sprayAccWgsl(packed)}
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
    let v = u32(w * tw.x * tw.y * tw.z * ACC_SCALE + 0.5);
    if (v == 0u) { continue; }
    accAdd(u32(c.x + DIMS.x * (c.y + DIMS.y * c.z)), v);
    let b = c / vec3i(8, 8, 4);
    atomicOr(&occ[u32(b.x + BLOCKS.x * (b.y + BLOCKS.y * b.z))], 1u);
  }
}`;
}

/** Torn water (anisotropy.ts sprayBelow): each simulation particle's spray share, at droplet weight voxel.y,
 * splatted into the spray grid as spraySplatSource does the white water's. */
function loneSplatSource(cfg: ShaderConfig, dims: readonly number[], blocks: readonly number[], packed: boolean): string {
  return /* wgsl */ `${prelude(cfg)}
@group(0) @binding(1) var<storage, read> shapes: array<vec4u>;
@group(0) @binding(2) var<storage, read_write> acc: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> occ: array<atomic<u32>>;
@group(0) @binding(4) var<uniform> voxel: vec4f;
${sprayAccWgsl(packed)}
const DIMS = vec3i(${dims[0]}, ${dims[1]}, ${dims[2]});
const BLOCKS = vec3i(${blocks[0]}, ${blocks[1]}, ${blocks[2]});
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let id = gid.x + gid.y * nwg.x * 64u;
  if (id >= params.numParticles) { return; }
  let s0 = shapes[2u * id];
  let p = bitcast<vec3f>(s0.xyz);
  if (p.x < 0.0) { return; }
  let w = unpack2x16float(shapes[2u * id + 1u].w).y * voxel.y;
  if (w < 0.01) { return; }
  let g = p / voxel.x - vec3f(0.5);
  let c0 = vec3i(floor(g));
  let f = g - vec3f(c0);
  for (var k = 0; k < 8; k = k + 1) {
    let o = vec3i(k & 1, (k >> 1) & 1, (k >> 2) & 1);
    let c = c0 + o;
    if (any(c < vec3i(0)) || any(c >= DIMS)) { continue; }
    let tw = select(1.0 - f, f, vec3<bool>(o == vec3i(1)));
    let v = u32(w * tw.x * tw.y * tw.z * ACC_SCALE + 0.5);
    if (v == 0u) { continue; }
    accAdd(u32(c.x + DIMS.x * (c.y + DIMS.y * c.z)), v);
    let b = c / vec3i(8, 8, 4);
    atomicOr(&occ[u32(b.x + BLOCKS.x * (b.y + BLOCKS.y * b.z))], 1u);
  }
}`;
}

/** The spray grid's texture: one channel where the device can write r16float from a shader
 * ("texture-formats-tier1"; a quarter of rgba16float, 1.1 GB of it at 23 M particles), else rgba16float. */
function sprayFormat(device: GPUDevice): "r16float" | "rgba16float" {
  return device.features.has("texture-formats-tier1") ? "r16float" : "rgba16float";
}

function sprayResolveSource(dims: readonly number[], format: string, packed: boolean): string {
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read> acc: array<u32>;
@group(0) @binding(1) var out: texture_storage_3d<${format}, write>;
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) g: vec3u) {
  if (any(g >= vec3u(${dims[0]}u, ${dims[1]}u, ${dims[2]}u))) { return; }
  let i = g.x + ${dims[0]}u * (g.y + ${dims[1]}u * g.z);
  let v = ${packed ? `f32((acc[i >> 1u] >> ((i & 1u) * 16u)) & 65535u) / ${SPRAY_SCALE_PACKED}.0` : `f32(acc[i]) / ${SPRAY_SCALE}.0`};
  textureStore(out, g, vec4f(v, 0.0, 0.0, 0.0));
}`;
}

/** The spray grid's voxels per side in render voxels: 1, or coarser where the render field is too big for
 * its accumulator to fit one storage buffer binding (the slabbed field's case, renderer.ts fieldSlabs) --
 * the smallest that fits and divides the field's dimensions (so its texels cover the domain exactly). */
export function sprayCoarsening(dims: readonly number[], maxVoxels: number): number {
  for (let k = 1; k <= 8; k++) {
    if (dims.some((d) => d % k !== 0)) continue;
    if (dims.reduce((n, d) => n * (d / k), 1) <= maxVoxels) return k;
  }
  throw new Error(`sprayCoarsening: no spray grid for a ${dims.join(" x ")} field fits ${maxVoxels} voxels`);
}

/** The spray grid's coarsening and accumulator for a field of `dims` under a binding of `bindingBytes`: a u32 a
 * voxel at the render field's resolution when that fits; else two voxels packed to a u32 at that resolution
 * (the street at render factor 2: 682 M voxels, 1.36 GB); else coarser (sprayCoarsening). */
export function sprayLayout(dims: readonly number[], bindingBytes: number): { coarse: number; packed: boolean } {
  const voxels = dims.reduce((n, d) => n * d, 1);
  if (voxels * 4 <= bindingBytes) return { coarse: 1, packed: false };
  if (Math.ceil(voxels / 2) * 4 <= bindingBytes) return { coarse: 1, packed: true };
  return { coarse: sprayCoarsening(dims, Math.floor(bindingBytes / 4)), packed: false };
}

/** The spray grid for one frame (see spraySplatSource). */
class SprayGrid {
  readonly texture: GPUTexture;
  readonly occupancy: GPUBuffer;
  private readonly acc: GPUBuffer | null = null;
  private readonly splat: { pipeline: GPUComputePipeline; group: GPUBindGroup } | null = null;
  private readonly resolve: { pipeline: GPUComputePipeline; group: GPUBindGroup } | null = null;
  private readonly lone: { pipeline: GPUComputePipeline; group: GPUBindGroup } | null = null;
  private readonly voxel: GPUBuffer | null = null;
  private readonly particleCapacity: number;
  private readonly cellVoxel: number;
  private readonly dims: number[];
  private readonly capacity: number;
  constructor(private readonly device: GPUDevice, inp: ReturnType<LiquidRenderer["pathTraceInputs"]>, readonly coarse: number, packed = false) {
    const ww = inp.whitewater;
    this.dims = ww ? inp.renderDims.map((d) => d / coarse) : [1, 1, 1];
    this.capacity = ww?.capacity ?? 0;
    this.particleCapacity = inp.particles.capacity;
    this.cellVoxel = inp.voxel * coarse;
    const blocks = [Math.ceil(this.dims[0]! / 8), Math.ceil(this.dims[1]! / 8), Math.ceil(this.dims[2]! / 4)];
    this.texture = device.createTexture({ size: this.dims, dimension: "3d", format: sprayFormat(device), usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING, label: "path trace spray" });
    this.occupancy = device.createBuffer({ size: Math.max(blocks[0]! * blocks[1]! * blocks[2]! * 4, 16), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label: "path trace spray blocks" });
    if (!ww) return;
    const n = this.dims[0]! * this.dims[1]! * this.dims[2]!;
    this.acc = device.createBuffer({ size: (packed ? Math.ceil(n / 2) : n) * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label: "path trace spray splat" });
    const voxel = (this.voxel = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
    device.queue.writeBuffer(voxel, 0, new Float32Array([inp.voxel * coarse, 0, 0, 0]));
    const sp = device.createComputePipeline({ layout: "auto", compute: { module: device.createShaderModule({ code: spraySplatSource(this.capacity, this.dims, blocks, packed), label: "spray splat" }), entryPoint: "main" } });
    this.splat = { pipeline: sp, group: device.createBindGroup({ layout: sp.getBindGroupLayout(0), entries: [ww.positions, ww.velocities, this.acc, this.occupancy, voxel].map((buffer, binding) => ({ binding, resource: { buffer } })) }) };
    const rp = device.createComputePipeline({ layout: "auto", compute: { module: device.createShaderModule({ code: sprayResolveSource(this.dims, sprayFormat(device), packed), label: "spray resolve" }), entryPoint: "main" } });
    this.resolve = { pipeline: rp, group: device.createBindGroup({ layout: rp.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: this.acc } }, { binding: 1, resource: this.texture.createView() }] }) };
    if (inp.particles.sprayShares) {
      const lp = device.createComputePipeline({ layout: "auto", compute: { module: device.createShaderModule({ code: loneSplatSource(inp.particles.config, this.dims, blocks, packed), label: "lone spray splat" }), entryPoint: "main" } });
      const res = [{ buffer: inp.particles.params }, inp.particles.shapes, { buffer: this.acc }, { buffer: this.occupancy }, { buffer: voxel }];
      this.lone = { pipeline: lp, group: device.createBindGroup({ layout: lp.getBindGroupLayout(0), entries: res.map((resource, binding) => ({ binding, resource })) }) };
    }
  }
  /** This frame's spray (none when the white water isn't live). */
  encode(encoder: GPUCommandEncoder, active: boolean, loneSpray = 0): void {
    encoder.clearBuffer(this.occupancy);
    if (!this.acc || !this.splat || !this.resolve) return;
    encoder.clearBuffer(this.acc);
    if (this.lone && this.voxel) this.device.queue.writeBuffer(this.voxel, 0, new Float32Array([this.cellVoxel, loneSpray, 0, 0]));
    const pass = encoder.beginComputePass({ label: "path trace spray" });
    if (this.lone && loneSpray > 0) {
      pass.setPipeline(this.lone.pipeline);
      pass.setBindGroup(0, this.lone.group);
      const g = Math.ceil(this.particleCapacity / 64);
      pass.dispatchWorkgroups(Math.min(g, 32768), Math.ceil(g / 32768));
    }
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
type ParticleInputs = ReturnType<LiquidRenderer["pathTraceInputs"]>["particles"];
interface WetGrid { nx: number; ny: number; nz: number; dx: number }

/**
 * Where the water has been, for wet surfaces (settings.wetHistory): a byte a simulation cell, packed four to
 * a u32, set for good once a particle or the narrow band's grid-carried interior is in the cell. Walls the
 * flood ran up stay dark and glossy to the height it reached, after it falls back; the shader reads it just
 * off the surface (wetSeen), trilinear, with a ragged edge. About 1 byte a cell, twice (the frame's marks
 * and the history): 170 MB on the street's 85 M cells.
 */
class WetHistory {
  readonly wet: GPUBuffer;
  private readonly now: GPUBuffer;
  private readonly mark: { pipeline: GPUComputePipeline; group: GPUBindGroup };
  private readonly update: { pipeline: GPUComputePipeline; group: GPUBindGroup };
  private readonly words: number;
  private readonly capacity: number;
  constructor(device: GPUDevice, inp: ParticleInputs) {
    const { nx, ny, nz } = inp.grid;
    const cells = nx * ny * nz;
    this.words = Math.ceil(cells / 4);
    this.capacity = inp.capacity;
    const bytes = Math.max(16, this.words * 4);
    this.wet = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label: "wet history" });
    this.now = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label: "wet now" });
    const head = `${prelude(inp.config)}
const DIMS = vec3i(${nx}, ${ny}, ${nz});
const CELLS: u32 = ${cells}u;`;
    const markCode = /* wgsl */ `${head}
@group(0) @binding(1) var<storage, read> positions: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> now: array<atomic<u32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let id = gid.x + gid.y * nwg.x * 64u;
  if (id >= params.numParticles) { return; }
  let p = positions[id];
  if (!(p.x >= 0.0)) { return; }
  let c = clamp(vec3i(floor(p.xyz * params.invDx)), vec3i(0), DIMS - vec3i(1));
  let i = u32(c.x + DIMS.x * (c.y + DIMS.y * c.z));
  atomicOr(&now[i >> 2u], 255u << ((i & 3u) * 8u));
}`;
    const vc = inp.virtualCells;
    const updateCode = /* wgsl */ `${head}
@group(0) @binding(1) var<storage, read> now: array<u32>;
@group(0) @binding(2) var<storage, read_write> wet: array<u32>;
${vc ? "@group(0) @binding(3) var<storage, read> virtualCells: array<u32>;" : ""}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let w = gid.x + gid.y * nwg.x * 64u;
  if (w >= ${this.words}u) { return; }
  var m = now[w] | (params.numParticles & 0u);
${vc ? `  for (var b = 0u; b < 4u; b = b + 1u) {
    let i = 4u * w + b;
    if (i < CELLS && virtualCells[i] != 0u) { m = m | (255u << (8u * b)); }
  }` : ""}
  wet[w] = wet[w] | m;
}`;
    const make = (code: string, label: string, res: GPUBindingResource[]) => {
      const pipeline = device.createComputePipeline({ layout: "auto", compute: { module: device.createShaderModule({ code, label }), entryPoint: "main" }, label });
      return { pipeline, group: device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: res.map((resource, binding) => ({ binding, resource })) }) };
    };
    this.mark = make(markCode, "wet marks", [{ buffer: inp.params }, { buffer: inp.positions }, { buffer: this.now }]);
    this.update = make(updateCode, "wet history", [{ buffer: inp.params }, { buffer: this.now }, { buffer: this.wet }, ...(vc ? [{ buffer: vc }] : [])]);
  }
  encode(encoder: GPUCommandEncoder): void {
    encoder.clearBuffer(this.now);
    const pass = encoder.beginComputePass({ label: "wet history" });
    const run = (k: { pipeline: GPUComputePipeline; group: GPUBindGroup }, n: number) => {
      pass.setPipeline(k.pipeline);
      pass.setBindGroup(0, k.group);
      const g = Math.ceil(n / 64);
      pass.dispatchWorkgroups(Math.min(g, 32768), Math.ceil(g / 32768));
    };
    run(this.mark, this.capacity);
    run(this.update, this.words);
    pass.end();
  }
}

/** The trace's read of WetHistory: wetSeen(p, n) on a solid's surface, wetSurf on a mesh's. */
function wetSampleWgsl(g: WetGrid): string {
  return /* wgsl */ `
const WET_DIMS = vec3i(${g.nx}, ${g.ny}, ${g.nz});
const WET_DX: f32 = ${g.dx};
@group(0) @binding(22) var<storage, read> wetH: array<u32>;
fn wetCell(c: vec3i) -> f32 {
  if (any(c < vec3i(0)) || any(c >= WET_DIMS)) { return 0.0; }
  let i = u32(c.x + WET_DIMS.x * (c.y + WET_DIMS.y * c.z));
  return f32((wetH[i >> 2u] >> ((i & 3u) * 8u)) & 255u) / 255.0;
}
// Wet where the flood has been, at a surface point p with outward normal n (0..1, times its strength): the
// history read a cell out from the wall, its edge (the high-water line, a splash's rim) ragged
fn wetSeen(p: vec3f, n: vec3f) -> f32 {
  if (P.aer2.y <= 0.0) { return 0.0; }
  let q = p + n * (0.75 * WET_DX);
  let g = q / WET_DX - vec3f(0.5);
  let c0 = vec3i(floor(g));
  let f = g - vec3f(c0);
  var h = 0.0;
  for (var k = 0; k < 8; k = k + 1) {
    let o = vec3i(k & 1, (k >> 1) & 1, (k >> 2) & 1);
    let tw = select(1.0 - f, f, vec3<bool>(o == vec3i(1)));
    h = h + tw.x * tw.y * tw.z * wetCell(c0 + o);
  }
  if (h <= 0.0) { return 0.0; }
  let rag = vnoise3(p / (0.7 * WET_DX)) * 0.6 + vnoise3(p / (0.23 * WET_DX)) * 0.4;
  return smoothstep(0.3, 0.6, h + 0.35 * (rag - 0.5)) * P.aer2.y;
}
// A mesh's material wet where the flood has been: darker and glossy (as mesh.ts's own wet paint)
fn wetSurf(s0: Surf, p: vec3f) -> Surf {
  var s = s0;
  if (any(s.emit > vec3f(0.0))) { return s; }
  let w = wetSeen(p, s.ng);
  if (w <= 0.0) { return s; }
  s.alb = s.alb * mix(1.0, 0.5, w);
  s.rough = mix(s.rough, 0.12, w);
  s.f0 = max(s.f0, vec3f(0.02 * w));
  return s;
}`;
}

function traceSource(lib: LibraryArgs, sprayCoarse: number, grid: WetGrid): string {
  const hasSolids = lib[0] !== null;
  return `${raymarchLibrary(...lib)}
${wetSampleWgsl(grid)}
// the spray grid's voxel, in render voxels (sprayCoarsening)
const SPRAY_COARSE: f32 = ${sprayCoarse}.0;
${meshWgsl(MESH_BASE)}
${DIELECTRIC_WGSL}
${AERATION_WGSL}
struct Pt {
  lens: vec4f,   // aperture (m), focus (m), bounces, sample index
  misc: vec4f,   // width, height, seed, clamp
  sun: vec4f,    // sun scale, cos of the sun disc's radius, shutter (simulated s open), interfaces
  water: vec4f,  // IOR, deep gain, foam density (per field.g per voxel), foam albedo
  extra: vec4f,  // foam phase g, reflect share, write features, sea detail on the simulated surface
  spray: vec4f,  // spray density (per droplet weight per voxel), albedo, phase g, caustic map on
  murk: vec4f,   // silt's in-scattered colour (rgb, at the surface), its extinction (per m)
  murk2: vec4f,  // the depth (m) the silt's light falls by e below where the path entered the water, mist threshold, mist weight, spray floor
  sea: vec4f,    // open-sea foam (seaFoam multiple), spray breakup, mist, rain
  foam2: vec4f,  // foam's weight outside the liquid, and under the surface's skin (at the bulk's density); spray's inside the liquid; unused
  aer: vec4f,    // aeration: odds, albedo, thin band (of the bulk's density), speed (m/s)
  aer2: vec4f,   // aeration's crest (curvature x voxel); wet history's strength; multiple scattering; unused
  lace: vec4f,   // foam lace, the foam that is solid, lace scale (m), lace's least density
  lampN: vec4f,  // lamps (count)
  lampAt: array<vec4f, ${MAX_LAMPS}>,   // position, beam (cosine power)
  lampFace: array<vec4f, ${MAX_LAMPS}>, // the way it faces
  lampCol: array<vec4f, ${MAX_LAMPS}>,  // colour x intensity (per steradian along its axis)
}

// Aeration's odds at a point on the liquid's surface (aeration.ts): fast and/or torn, by the density along the
// surface's own normal (thin) and its mean curvature (a crest)
fn aerSurf(p: vec3f) -> f32 {
  if (P.aer.x <= 0.0) { return 0.0; }
  let s = vec4f(P.aer.x, P.aer.z, P.aer2.x, P.aer.w);
  let speed = select(0.0, length(flowAt(p)), P.aer.w > 0.0);
  if (P.aer.z >= 1.0) { return aerationOdds(s, 0.0, 0.0, speed); }
  let v = view.voxel;
  let e = 2.0 * v;
  let xp = densityPt(p + vec3f(e, 0.0, 0.0));
  let xm = densityPt(p - vec3f(e, 0.0, 0.0));
  let yp = densityPt(p + vec3f(0.0, e, 0.0));
  let ym = densityPt(p - vec3f(0.0, e, 0.0));
  let zp = densityPt(p + vec3f(0.0, 0.0, e));
  let zm = densityPt(p - vec3f(0.0, 0.0, e));
  let g = -vec3f(xp - xm, yp - ym, zp - zm);
  let n = select(vec3f(0.0, 1.0, 0.0), normalize(g), dot(g, g) > 1e-12);
  let nIn = densityPt(p - n * e);
  let inward = max(nIn, densityPt(p - n * 2.0 * e));
  var curvature = 0.0;
  if (P.aer2.x > 0.0) { curvature = meanCurvature(densityPt(p), xp, xm, yp, ym, zp, zm, densityPt(p + n * e), nIn, v); }
  return aerationOdds(s, inward, curvature, speed);
}

// Foam's weight at a field sample: full in the surface's skin, foamInAir outside the liquid, falling to foamDeep
// as the density reaches the bulk's (bubbles under the skin)
// Spray's extinction at a field sample (per m): in the air less the floor (lone droplets), inside the liquid by
// sprayInWater (1: the same as in the air, floor and all)
fn spraySig(sp: f32, r: f32) -> f32 {
  if (r >= view.iso && P.foam2.z != 1.0) { return sp * P.foam2.z * P.spray.x / view.voxel; }
  return sprayOver(sp) * P.spray.x / view.voxel;
}
fn foamWeight(r: f32) -> f32 {
  if (r < view.iso) { return P.foam2.x; }
  return mix(1.0, P.foam2.y, smoothstep(view.iso + 0.15, 1.0, r));
}

// Through the water from ro along rd for t: the transmittance, and the light scattered toward the path (the
// look's deep colour by its absorption, plus the silt's, darker the deeper below yIn, where the path came in)
struct WaterSeg { T: vec3f, L: vec3f }
fn waterSeg(ro: vec3f, rd: vec3f, t: f32, yIn: f32) -> WaterSeg {
  let a = view.absorption;
  let k = P.murk.w;
  let sig = a + vec3f(k);
  let tt = min(t, 1e4);
  let ym = ro.y + rd.y * min(tt, 3.0 / max(sig.x, 1e-3)) * 0.5;
  let below = max(yIn - ym, 0.0);
  let silt = P.murk.rgb * exp(-below / max(P.murk2.x, 1e-4));
  let src = (a * view.deep * P.water.y + k * silt) / sig;
  let T = exp(-tt * sig);
  return WaterSeg(T, (1.0 - T) * src);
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
fn sprayPt(p: vec3f) -> f32 {
  // read a random step away down the wind (a little across and up): averaged over the samples, the splatted
  // spray's round puffs low on a crest smear into torn streaks, not popcorn
  var q = p;
  if (P.sea.y > 0.0) {
    let w = vec3f(SEA_WIND.x, 0.0, SEA_WIND.y);
    q = p + w * ((rand() - 0.5) * 1.4) + vec3f(-SEA_WIND.y, 0.0, SEA_WIND.x) * ((rand() - 0.5) * 0.3) + vec3f(0.0, (rand() - 0.5) * 0.2, 0.0);
  }
  let d = textureSampleLevel(sprayTex, fieldSampler, warp(q) / view.domain, 0.0).r * sprayEdge(p);
  return d * sprayBreak(p, d);
}
// The spray's density over its floor (sprayFloor, P.murk2.w): faded in across it, not cut at it (a cut
// gave every puff a hard rim)
fn sprayOver(sp: f32) -> f32 { let f = smoothstep(0.6 * P.murk2.w, 2.5 * P.murk2.w + 1e-4, sp); return sp * f * f; }
// The spray thins out over the last SPRAY_EDGE metres to the tank's sides, where the open sea (no spray
// volume) takes over: spindrift blown downwind into a side's zone stopped dead at the tank's wall, a
// soft-edged column of haze standing off the crest.
const SPRAY_EDGE: f32 = 25.0;
fn sprayEdge(p: vec3f) -> f32 {
  if (view.seaOn < 0.5) { return 1.0; }
  let e = min(min(p.x, view.domain.x - p.x), min(p.z, view.domain.z - p.z));
  return smoothstep(0.0, SPRAY_EDGE, e);
}
// The spray's breakup (sprayBreakup, P.sea.y): sheets tearing into clumps. Value noise a voxel or two
// across (a finer octave on it), carried downwind as spindrift goes (0.4 of the wind) and drawn out
// along it. Where the spray is dense (several times its floor) the cut sits low and the sheet holds;
// where it thins the cut rises, so it tears into clumps with clear air between, not into a fine
// even grain of specks. The mean stays near 1.
fn ihash3(c: vec3i) -> f32 {
  var h = (u32(c.x) * 1597334677u) ^ (u32(c.y) * 3812015801u) ^ (u32(c.z) * 2798796415u);
  h = (h ^ (h >> 16u)) * 2246822519u;
  h = (h ^ (h >> 13u)) * 3266489917u;
  return f32(h ^ (h >> 16u)) * (1.0 / 4294967296.0);
}
fn vnoise3(q: vec3f) -> f32 {
  let c = vec3i(floor(q));
  let f = q - floor(q);
  let u = f * f * (3.0 - 2.0 * f);
  let x0 = mix(mix(ihash3(c), ihash3(c + vec3i(1, 0, 0)), u.x), mix(ihash3(c + vec3i(0, 1, 0)), ihash3(c + vec3i(1, 1, 0)), u.x), u.y);
  let x1 = mix(mix(ihash3(c + vec3i(0, 0, 1)), ihash3(c + vec3i(1, 0, 1)), u.x), mix(ihash3(c + vec3i(0, 1, 1)), ihash3(c + vec3i(1, 1, 1)), u.x), u.y);
  return mix(x0, x1, u.z);
}
fn sprayBreak(p: vec3f, d: f32) -> f32 {
  if (P.sea.y <= 0.0 || d <= 0.0) { return 1.0; }
  let drift = vec3f(SEA_WIND.x, 0.0, SEA_WIND.y) * (0.4 * SEA_WIND.z * (view.time + blurT));
  // in the wind's frame, drawn out along it threefold: droplets torn off in streaks
  let r = p - drift;
  let along = dot(r.xz, SEA_WIND.xy);
  let across = dot(r.xz, vec2f(-SEA_WIND.y, SEA_WIND.x));
  // the clumps' size wanders (1 to 3.5 voxels) over patches several metres across: not one grain
  // big torn sheets where the spray is dense (near where it leaves the water), smaller clumps as it
  // thins downwind, and the thinnest a fine, even mist; wandering a little over patches either way
  let dense = smoothstep(P.murk2.w, 5.0 * P.murk2.w + 1e-4, d);
  let big = vnoise3(r / (6.0 * view.voxel) + vec3f(5.0, 1.0, 9.0));
  let q = vec3f(along / 3.0, r.y * 1.3, across) / (mix(0.7, 4.5, clamp(0.7 * dense + 0.3 * big, 0.0, 1.0)) * view.voxel);
  let n = 0.6 * vnoise3(q) + 0.28 * vnoise3(q * 2.3 + vec3f(11.0, 5.0, 3.0)) + 0.12 * vnoise3(q * 5.9 + vec3f(2.0, 7.0, 13.0));
  let mist = 1.0 - smoothstep(0.0, 0.25, dense);
  // a dense core holds as a sheet (only the deepest dips cut, and not boosted: boosted, a sheet's
  // shadowed side went sooty); thin spray tears, kept a little denser in what's left
  let cut = mix(0.56, 0.16, dense);
  let m = mix(smoothstep(cut - 0.08, cut + 0.14, n), 0.55 + 0.45 * n, 0.6 * mist);
  return mix(1.0, mix(1.9, 1.0, dense) * m, P.sea.y);
}
// Foam lace (P.lace): the field's foam g as a density that reads as structured white water. Where g reaches
// the solid level it is solid; below, only where a wind-streaked noise (lace.z metres across, finer lace on
// it) clears the line set by the cover is it kept, at least lace.w dense, so it breaks into strands and
// patches over dark water.
fn foamLaced(p: vec3f, g0: f32) -> f32 {
  if (P.lace.x <= 0.0 || g0 <= 0.0) { return g0; }
  // streaked along the water's own flow where it runs (down a crest's face, round the hull), along the
  // wind elsewhere: long thin strands that thin out at their edges, not clumps
  let fl = flowAt(p).xz;
  let sp = length(fl);
  let dir = normalize(mix(SEA_WIND.xy, fl / max(sp, 1e-3), smoothstep(0.5, 2.0, sp)));
  // the foam's density read a random step away along the flow (and a little across it): averaged over
  // the samples, the field's hard-edged clumps of white smear into streaks that thin out
  let jd = vec3f(dir.x, 0.0, dir.y) * ((rand() - 0.5) * 1.6) + vec3f(-dir.y, 0.0, dir.x) * ((rand() - 0.5) * 0.35) + vec3f(0.0, (rand() - 0.5) * 0.15, 0.0);
  let g = fieldPt(p + jd * P.lace.z).g;
  if (g <= 0.0) { return 0.0; }
  let cover = clamp(g / P.lace.y, 0.0, 1.0);
  let r = p - vec3f(SEA_WIND.x, 0.0, SEA_WIND.y) * (0.03 * SEA_WIND.z * (view.time + blurT));
  let along = dot(r.xz, dir);
  let across = dot(r.xz, vec2f(-dir.y, dir.x));
  // not one cell size everywhere: the lace's scale wanders (0.5 to 2 x laceScale) over patches
  // several times its size, so some foam is broad and some is fine
  let big = vnoise3(vec3f(r.x, 0.0, r.z) / (8.0 * P.lace.z) + vec3f(3.0, 0.0, 7.0));
  let sc = P.lace.z * mix(0.5, 2.0, big * big);
  let q = vec3f(along / 9.0, r.y * 2.0, across * 1.3) / sc;
  let n0 = 0.55 * vnoise3(q) + 0.3 * vnoise3(q * 2.9 + vec3f(7.0, 3.0, 1.0)) + 0.15 * vnoise3(q * 7.3 + vec3f(1.0, 9.0, 4.0));
  // old, thin foam is a web of thin strands (ridged noise), fresh foam is patches
  let n = mix(n0, 1.0 - abs(2.0 * n0 - 1.0), 0.75 * (1.0 - cover));
  let line = 1.0 - sqrt(cover);
  let keep = smoothstep(line - 0.14, line + 0.2, n);
  // the floor (laceMin) only in a strand's core, and full only in fresh foam: old lace stays thin and
  // grey, the fresh patches bright; a strand's edges keep the field's own thin density
  let fl0 = P.lace.w * mix(0.3, 1.0, smoothstep(0.2, 0.8, cover));
  return mix(g, keep * mix(g, max(g, fl0), keep * keep), P.lace.x);
}

// emptySkip over the field's blocks and the spray's
fn skipPt(p: vec3f, rd: vec3f) -> f32 {
  let s = emptySkip(p, rd);
  if (s <= 0.0) { return 0.0; }
  let counts = (vec3i(round(view.domain / (view.voxel * SPRAY_COARSE))) + vec3i(7, 7, 3)) / vec3i(8, 8, 4);
  let b = vec3i(floor(p / (view.voxel * SPRAY_COARSE * OCC_BLOCK)));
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
    var sp = sprayPt(ro + rd * t);
    empty = s.r == 0.0 && s.g == 0.0 && sp == 0.0;
    // a sub-grid blob (a stray particle or two: the density never rises well past the surface's within two
    // voxels in) is spray, not a drop the size of a voxel: its density joins the spray medium
    var blob = false;
    if (!inside && s.r >= view.iso && P.murk2.y > 0.0) {
      let deeper = max(densityPt(ro + rd * (t + view.voxel)), densityPt(ro + rd * (t + 2.0 * view.voxel)));
      blob = max(s.r, deeper) < view.iso * (1.0 + P.murk2.y);
      if (blob) { sp = sp + s.r / view.iso * P.murk2.z; empty = false; }
    }
    if ((s.r >= view.iso) != inside && !blob) {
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
    let sigF = foamLaced(ro + rd * t, s.g) * foamWeight(s.r) * P.water.z / view.voxel;
    // (less the floor: a lone droplet's splat, or a stray blob's, is a soft puff a voxel across, not spray)
    let sigS = spraySig(sp, s.r);
    let sig = sigF + sigS;
    if (sig > 0.0) {
      tau = tau + sig * ds;
      if (tau >= tgt) { return vec2f(max(t - (tau - tgt) / sig, prev), select(7.0, 2.0, rand() * sig < sigF)); }
    }
    prev = t;
    t = t + ds;
    // a last sample just inside the tank's side: a surface the ray meets within a step of it was
    // missed, and the open sea's march leaves crossings inside the footprint to the field -- a ray
    // grazing the water there met neither, and showed the sky: a bright line along the seam
    if (t > t1 && prev < t1 - 1e-4) { t = t1 - 1e-4; }
  }
  if (box.y < tMax) { return vec2f(box.y, 4.0); }
  return vec2f(tMax, 0.0);
}

// Sunlight reaching p along a straight line (no refraction): through the liquid's absorption and both
// its surfaces' Fresnel losses at the sun's angle, the foam, the solids and the meshes. For surfaces the
// sun pass doesn't know (meshes, foam): no caustics, but shadows and the water's colour.
fn sunTransmit(p: vec3f) -> vec3f {
  if (meshOccluded(p, view.lightDir, 1e30)) { return vec3f(0.0); }
  return sunMedium(p);
}
// sunTransmit less the meshes (the hull, its houses and gear): the liquid, foam, spray, solids and open sea
fn sunMedium(p: vec3f) -> vec3f {
  let l = view.lightDir;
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
      tau = tau + (foamLaced(p + l * t, s.g) * foamWeight(s.r) * P.water.z / view.voxel + spraySig(sprayPt(p + l * t), s.r)) * ds;
      if (tau > 60.0) { return vec3f(0.0); }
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

// One of the lamps (P.lampAt: a ship's floods and navigation lights), drawn at random, as a point light
// from x: its direction (xyz) and the light arriving (rgb, already times the lamp count for the draw),
// shadowed by the meshes (the lamp's own housing too, behind it). Nothing: no lamps, or none reaches.
struct LampLight { dir: vec3f, E: vec3f, dist: f32, nav: bool }
fn lampLight(x: vec3f) -> LampLight {
  var out: LampLight;
  out.dir = vec3f(0.0, 1.0, 0.0);
  out.E = vec3f(0.0);
  out.dist = 1e9;
  out.nav = false;
  let n = u32(P.lampN.x);
  if (n == 0u) { return out; }
  let k = min(u32(rand() * f32(n)), n - 1u);
  let d = P.lampAt[k].xyz - x;
  let dist = length(d);
  if (dist < 0.05) { return out; }
  let dir = d / dist;
  // its beam: a cosine power about the way it faces (a navigation light, low: all round its side)
  let c = max(dot(-dir, P.lampFace[k].xyz), 0.0);
  let beam = select(pow(c, P.lampAt[k].w), 0.35 + 0.65 * c, P.lampAt[k].w < 1.0);
  if (beam <= 0.0) { return out; }
  if (meshOccluded(x, dir, max(dist - 0.35, 0.0))) { return out; }
  out.dir = dir;
  out.dist = dist;
  out.nav = P.lampAt[k].w < 1.0;
  out.E = P.lampCol[k].rgb * beam / max(dist * dist, 1.0) * f32(n);
  return out;
}
// Every lamp on a surface (meshes): summed rather than one drawn at random (one of a dozen, times a dozen,
// speckled the house's paint), each kept a metre off (a lamp is no point that close) and seen through a
// roughness of at least 0.35 (a point light's glint on wet paint is a firefly, not a highlight).
// the most a lamp's lens gives off seen in a reflection or through water (its own radiance is ~400)
const LAMP_GLINT: f32 = 6.0;
// how far (m) a floodlight lights the spray and white water round it at full strength (and its fall-off beyond)
const LAMP_HALO: f32 = 1.5;
const LAMP_HALO_MAX: f32 = 0.6;
fn lampsOnSurface(x: vec3f, sf0: Surf, wo: vec3f) -> vec3f {
  let n = u32(P.lampN.x);
  if (n == 0u) { return vec3f(0.0); }
  var sf = sf0;
  sf.rough = max(sf.rough, 0.35);
  var sum = vec3f(0.0);
  for (var k = 0u; k < n; k = k + 1u) {
    let d = P.lampAt[k].xyz - x;
    let dist = length(d);
    if (dist < 0.05) { continue; }
    let dir = d / dist;
    if (dot(dir, sf.ng) <= 0.0) { continue; }
    let c = max(dot(-dir, P.lampFace[k].xyz), 0.0);
    let beam = select(pow(c, P.lampAt[k].w), 0.35 + 0.65 * c, P.lampAt[k].w < 1.0);
    if (beam <= 0.0) { continue; }
    if (meshOccluded(x, dir, max(dist - 0.35, 0.0))) { continue; }
    sum = sum + brdfCos(sf, wo, dir) * P.lampCol[k].rgb * beam / max(dist * dist, 1.0);
  }
  return sum;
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
// The storm's air along the camera ray, to tHit (the first thing it met; 1e30: the sky), over L:
// - mist (P.sea.z, extinction per metre at the still level): spindrift and rain haze, thinning with
//   height over MIST_HEIGHT, lit by the sky and, forwards, the sun; and rain's own haze (P.sea.w);
// - rain (P.sea.w, a multiple of a heavy shower): drops as streaks on sheets across the view at a
//   score of depths out to 70 m (each sheet a grid of drops, so a camera ray needs no search), falling
//   at 9 m/s, driven by the wind, smeared over the shutter. Further off, rain is the haze.
const MIST_HEIGHT: f32 = 7.0;
fn stormAir(ro: vec3f, rd: vec3f, tHit: f32, L: vec3f) -> vec3f {
  let t1 = min(tHit, 4000.0);
  let h0 = ro.y - view.seaLevel;
  var tau = P.sea.w * 0.0008 * t1;
  if (abs(rd.y) < 1e-4) { tau = tau + P.sea.z * exp(-h0 / MIST_HEIGHT) * t1; }
  else { tau = tau + P.sea.z * MIST_HEIGHT / rd.y * (exp(-h0 / MIST_HEIGHT) - exp(-(h0 + rd.y * t1) / MIST_HEIGHT)); }
  let T = exp(-max(tau, 0.0));
  let cosS = dot(rd, view.lightDir);
  let air = skyDome(normalize(vec3f(rd.x, max(rd.y, 0.03), rd.z))) * 0.85 + view.sunColor * phaseHG(cosS, 0.65) * 0.25;
  var out = L * T + air * (1.0 - T);
  if (P.sea.w <= 0.0) { return out; }
  // The drops: falling at 9 m/s, carried by the wind and a gusting crosswind (a slant across the view),
  // smeared over the shutter into streaks. They lie on sheets across the view at depths where a streak
  // spans about 70 pixels (near) down to 5 (far), so length goes with depth; each sheet is a lattice of
  // drops along the fall, kept in gusty patches (a slow noise drifting with the wind), each drop's streak
  // a little longer or shorter. Near drops are out of focus: wider, fainter. Further off, rain is the haze.
  let tNow = view.time;
  let right = normalize(cross(rd, vec3f(0.0, 1.0, 0.0)));
  let up = cross(right, rd);
  let cross2 = vec3f(-SEA_WIND.y, 0.0, SEA_WIND.x);
  let gustT = sin(0.7 * tNow) * 0.5 + sin(1.9 * tNow + 1.3) * 0.3;
  let vel = vec3f(SEA_WIND.x, 0.0, SEA_WIND.y) * (0.5 * SEA_WIND.z) + cross2 * (SEA_WIND.z * (0.22 + 0.12 * gustT)) + vec3f(0.0, -9.0, 0.0);
  let vs = vec2f(dot(vel, right), dot(vel, up));
  let dir2 = normalize(vs);
  let nrm2 = vec2f(-dir2.y, dir2.x);
  let shutter = max(P.sun.z, 0.004);
  let streakW = length(vs) * shutter;
  let pix = 2.0 / (view.viewport.y * view.viewProj[1][1]);
  let dNear = streakW / (70.0 * pix);
  let dFar = streakW / (5.0 * pix);
  let drop = 0.003;
  // a drop shows the bright sky above it (refracted through it) and, near the sun, a glint
  let lit = skyDome(vec3f(0.0, 1.0, 0.0)) * 2.5 + skyDome(normalize(vec3f(rd.x, 0.35, rd.z))) * 1.5 + view.sunColor * phaseHG(cosS, 0.8) * 1.5;
  var cov = 0.0;
  for (var i = 0; i < 16; i = i + 1) {
    // (fixed depths: each sheet the same lattice for every sample, or they average away)
    let d = dNear * pow(dFar / dNear, (f32(i) + 0.5) / 16.0);
    if (d > t1) { break; }
    let p = ro + rd * d;
    // the sheet's coordinates, moving with the drops: along the fall and across it
    let q = vec2f(dot(p, right), dot(p, up)) - vs * tNow;
    let along = dot(q, dir2);
    let across = dot(q, nrm2);
    let px = d * pix;
    let cw = 22.0 * px;
    let ch = 4.0 * streakW;
    let cell = vec2i(i32(floor(across / cw)), i32(floor(along / ch)));
    let hx = ihash3(vec3i(cell, i + 3));
    let hy = ihash3(vec3i(cell, i + 57));
    let hl = ihash3(vec3i(cell, i + 91));
    // gusts: sheets of rain and gaps, drifting with the wind
    let gp = (p - vec3f(SEA_WIND.x, 0.0, SEA_WIND.y) * (SEA_WIND.z * 0.5 * tNow)) / 18.0;
    let gust = smoothstep(0.38, 0.72, vnoise3(vec3f(gp.x, gp.y * 0.4 + 0.3 * tNow, gp.z)));
    let keep = ihash3(vec3i(cell, i + 113)) < 0.55 * P.sea.w * gust;
    if (!keep) { continue; }
    let ax = (f32(cell.x) + 0.2 + 0.6 * hx) * cw;
    let by = (f32(cell.y) + hy * 0.7) * ch;
    let len = streakW * (0.6 + 0.8 * hl);
    // out of focus near the camera: wider and fainter
    let blur = 1.0 + 3.0 * (1.0 - smoothstep(dNear, dNear * 4.0, d));
    let w = max(drop, px) * blur;
    let u = along - by;
    let ends = smoothstep(0.0, 0.25 * len, u) * smoothstep(len, 0.75 * len, u);
    cov = cov + smoothstep(w, 0.0, abs(across - ax)) * ends * (drop / w);
  }
  return mix(out, lit, clamp(cov, 0.0, 0.6));
}

// cos of the real sun's angular radius (0.27 degrees)
const SUN_DIRECT_COS: f32 = 0.99998890;
fn skyPt(rd: vec3f, specular: bool, direct: bool) -> vec3f {
  var c = skyDome(rd);
  // (seen straight from the camera, the sun is its real size whatever sunRadius widens for glints:
  // the same light from a smaller disc)
  let rim = select(P.sun.y, max(P.sun.y, SUN_DIRECT_COS), direct);
  if (specular && dot(rd, view.lightDir) > rim) { c = c + view.sunColor * P.sun.x / (6.2831853 * (1.0 - rim)); }
  return c;
}

${hasSolids ? `fn solidAlbedoAt(p: vec3f, n: vec3f, t: f32) -> vec3f { return solidAlbedo(materialOf(sceneMaterial(p)), p, n, t) * (1.0 - 0.45 * max(wetness(p, n), wetSeen(p, n))); }
fn solidNormalAt(p: vec3f) -> vec3f { return solidGradient(p); }
// the shading normal: the meadow's steep slopes carry relief (steepBump)
fn solidShadingNormal(p: vec3f, n: vec3f) -> vec3f { return select(n, steepBump(p, n, 1.0), materialOf(sceneMaterial(p)).pattern == 5u); }` : `fn solidAlbedoAt(p: vec3f, n: vec3f, t: f32) -> vec3f { return vec3f(0.5); }
fn solidNormalAt(p: vec3f) -> vec3f { return vec3f(0.0, 1.0, 0.0); }
fn solidShadingNormal(p: vec3f, n: vec3f) -> vec3f { return n; }`}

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
  var yIn = ro.y;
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
  // spray scatterings: every third counts as a bounce (light finds its way out of a thick cloud of
  // spray only after many; cut at the bounce budget, the cloud's inside went dark)
  var sprayHits = 0;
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
          let ws = waterSeg(ro, rd, t, yIn);
          let T = ws.T;
          L = L + thr * ws.L;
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
        L = L + thr * waterSeg(ro, rd, 1e30, yIn).L;
        break;
      }
      let ws = waterSeg(ro, rd, t, yIn);
      let T = ws.T;
      L = L + thr * ws.L;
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
      let cosS = dot(rd, view.lightDir);
      let blocked = meshOccluded(p, view.lightDir, 1e30);
      let Tm = sunMedium(p);
      let Ts = select(Tm, vec3f(0.0), blocked);
      L = L + thr * sunE * phaseHG(cosS, gph) * Ts;
      // multiple scattering the path's few bounces can't carry, in dense spray and white water (the
      // octave approximation: further terms each with less weight, less extinction and a rounder phase):
      // thick spray lit by many bounces is bright grey-white, not a dark smoke where single scattering
      // is shadowed. Added only as far as the single term is shadowed, so thin spray is unchanged.
      // A hull in the sun's way shades the single term only: in a thick cloud light diffuses round it
      // from the sunlit spray on either side, so the octaves see past it, at part strength.
      let shade = 1.0 - min(Ts, vec3f(1.0));
      let To = Tm * select(1.0, 0.45, blocked);
      L = L + thr * sunE * shade * P.aer2.z * (0.5 * pow(To, vec3f(0.25)) * phaseHG(cosS, 0.5 * gph) + 0.25 * pow(To, vec3f(0.06)) * phaseHG(cosS, 0.25 * gph));
      // ... and the sky's: under overcast the dome is most of the light, and a hull or a crest in the
      // sun's way hides only part of it. Inside dense spray (where the paths, cut at the bounce budget,
      // can't carry it out) a lift from the sky in one cosine-weighted direction over the upper
      // hemisphere, seen past the meshes (a cheap estimate of the dome's open share), not gated by the sun.
      if (ev == 7u) {
        let thick = smoothstep(0.5 * P.murk2.w, 4.0 * P.murk2.w + 1e-4, sprayPt(p));
        if (thick > 0.0 && P.aer2.z > 0.0) {
          let ds = cosineAbout(vec3f(0.0, 1.0, 0.0));
          if (!meshOccluded(p, ds, 1e30)) { L = L + thr * (0.5 * thick * P.aer2.z) * skyPt(ds, false, false); }
        }
      }
      // the ship's lamps, glowing in the spray and the white water round it: a floodlight only as a
      // small halo (a couple of metres; lit out to its 1/d^2 the spray round the house was a cloud of
      // coloured smoke), a navigation light not at all (its red and green tinted the spray pink)
      let lamp = lampLight(p);
      // (saturating softly towards LAMP_HALO_MAX: the spray right at the lamp glows, not a clipped blob)
      if (!lamp.nav) {
        let h = lamp.E * exp(-max(lamp.dist - LAMP_HALO, 0.0) / LAMP_HALO) * phaseHG(dot(rd, lamp.dir), gph);
        L = L + thr * h * (LAMP_HALO_MAX / (LAMP_HALO_MAX + max(h.r, max(h.g, h.b))));
      }
      ro = p;
      rd = sampleHGDir(rd, gph);
      specular = false;
      if (ev == 7u) { sprayHits = sprayHits + 1; if (sprayHits % 3 == 1) { bounces = bounces + 1; } }
      else { bounces = bounces + 1; }
    } else if (ev == 1u || ev == 3u || ev == 5u || ev == 6u) {
      // an interface
      var n: vec3f;
      if (ev == 1u) {
        n = normalPt(p);
        // the sea's finer waves on the simulated water (seaDetail), on its upper side
        if (view.seaOn > 0.5 && P.extra.w > 0.0 && n.y > 0.0) {
          let detail = oceanDetailSeen(p.xz, rd, travelled);
          n = normalize(n - vec3f(detail.y, 0.0, detail.z) * (P.extra.w * n.y * swellRamp(view.time) * seaGust(p.xz, view.time)));
        }
        // across the seam the surface is the open sea's (seaField): its normal and roughness too, as
        // the open sea's own (ev 6) has them (a seam that kept the field's showed as a line)
        if (view.seaOn > 0.5 && n.y > 0.0) {
          let w = 1.0 - smoothstep(0.0, SEA_SEAM, seamInward(p.xz));
          if (w > 0.0) {
            let sn = seaNormal(p, rd, travelled);
            let sd = sqrt(max(sn.w, 0.0)) * w;
            n = normalize(mix(n, sn.xyz, w) + vec3f(gauss() * sd, 0.0, gauss() * sd));
          }
        }
      }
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
      // the sea's foam on its upper side (seaFoam): a diffuse white surface there instead; and torn, aerated water
      // (aeration) on the liquid's outside: diffuse white-brown
      let seaFoamed = !inWater && P.sea.x > 0.0 && view.seaOn > 0.5 && (ev == 6u || ev == 1u || ev == 3u) && n.y > 0.2
        && rand() < P.sea.x * seaFoam(p.xz, view.time + blurT);
      let aerated = !seaFoamed && !inWater && ev == 1u && rand() < aerSurf(p);
      if (seaFoamed || aerated) {
        let alb = select(vec3f(0.8, 0.82, 0.83), P.aer.y * vec3f(1.0, 0.94, 0.84), aerated);
        if (fFirst) { fNrm = n; fVel = select(vec3f(0.0), flowAt(p), ev != 6u); fFirst = false; }
        if (!fAlbDone) { fAlb = tint * alb; fAlbDone = true; }
        let x = p + n * 1e-3;
        let cosL = dot(n, view.lightDir);
        if (cosL > 0.0) { L = L + thr * alb * 0.31830989 * sunE * cosL * sunTransmit(x); }
        thr = thr * alb;
        ro = x;
        rd = cosineAbout(n);
        tStart = select(0.0, view.voxel * 0.75, ev == 1u);
        specular = false;
        bounces = bounces + 1;
        interfaces = interfaces + 1;
        if (bounces > i32(P.lens.z)) { break; }
        continue;
      }
      if (fFirst) { fNrm = n; fVel = select(vec3f(0.0), flowAt(p), ev != 6u); fFirst = false; }
      let e = dielectricEvent(rd, n, inWater, ior, select(0.0, P.extra.y, specular), rand());
      thr = thr * e.weight;
      rd = e.dir;
      if (e.crossed) { inWater = !inWater; if (inWater) { yIn = p.y; } }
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
      else if (kind == 2u) { n = solidNormalAt(p); alb = solidAlbedoAt(p, n, travelled); n = solidShadingNormal(p, n); }
      else if (kind == 4u) {
        n = boatNormal(p);
        alb = select(vec3f(0.85, 0.84, 0.8), vec3f(0.12, 0.16, 0.22), p.y - view.seaLevel < 0.15);
        viaSunPass = false;
      }
      if (dot(n, rd) > 0.0) { n = -n; }
      if (kind == 3u) {
        // a mesh: its material and BRDF (pathtrace/mesh.ts)
        let sf = wetSurf(meshSurface(p, rd), p);
        if (fFirst) { fNrm = sf.n; fVel = meshVelocity(p); fFirst = false; }
        if (!fAlbDone) { fAlb = tint * sf.alb; fAlbDone = true; }
        // a lamp: its light, and the path ends there. Seen directly, in full; through a chain of interfaces
        // (its reflection in the sea, jittered by the sea's fine roughness) clamped, as a glint not a
        // firefly; after a scatter, nothing: the lamps are already lit there as point lights (lampLight,
        // lampsOnSurface), and the lens found by chance on top of that was a speck of 400.
        if (any(sf.emit > vec3f(0.0))) {
          if (specular) { L = L + thr * select(min(sf.emit, vec3f(LAMP_GLINT)), sf.emit, interfaces == 0); }
          break;
        }
        L = L + thr * sf.glow;
        let wo = -rd;
        let x = p + sf.ng * 2e-3;
        let fs = brdfCos(sf, wo, view.lightDir);
        if (any(fs > vec3f(0.0))) { L = L + thr * fs * sunE * sunTransmit(x); }
        // the lamps on the ship's own deck and gear (and on anything near it)
        L = L + thr * lampsOnSurface(x, sf, wo);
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
      L = L + thr * select(skyPt(rd, specular, interfaces == 0 && bounces == 0), view.deep * P.water.y, inWater);
      break;
    }
    if (bounces > i32(P.lens.z)) { break; }
    if (bounces >= 2) {
      let q = clamp(max(thr.r, max(thr.g, thr.b)), 0.05, 1.0);
      if (rand() > q) { break; }
      thr = thr / q;
    }
  }
  // the storm's air on the camera ray (mist, rain): before the glass, which none of the storm scenes have
  if (P.sea.z > 0.0 || P.sea.w > 0.0) { L = stormAir(camO, camD, tFirst, L); }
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
  /** Point lights: a ship's lamps (ShipSet.lampsAt), up to MAX_LAMPS; set per frame. */
  lamps: PointLamp[] = [];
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
  private readonly wet: WetHistory;

  constructor(private readonly device: GPUDevice, private readonly renderer: LiquidRenderer) {
    const inputs = renderer.pathTraceInputs();
    const layout = sprayLayout(inputs.renderDims, device.limits.maxStorageBufferBindingSize);
    this.spray = new SprayGrid(device, inputs, layout.coarse, layout.packed);
    this.wet = new WetHistory(device, inputs.particles);
    const code = traceSource(inputs.library, this.spray.coarse, inputs.particles.grid);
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
    this.uniform = device.createBuffer({ size: (52 + 4 + 12 * MAX_LAMPS) * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: "liquid path trace" });
    this.resolveSize = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.meshBuf = new MeshBuffers(device);
  }

  /** Marks where the water is now in the wet history (settings.wetHistory): once a frame, every frame in
   * order, before the frame is drawn -- a still's frames before it too. Nothing when wetHistory is 0. */
  accumulateWet(): void {
    if (this.settings.wetHistory <= 0) return;
    const enc = this.device.createCommandEncoder();
    this.wet.encode(enc);
    this.device.queue.submit([enc.finish()]);
  }

  /** The trace shader's compile errors for this renderer's scene (none: []). */
  static async checkShader(device: GPUDevice, renderer: LiquidRenderer): Promise<string[]> {
    const inputs = renderer.pathTraceInputs();
    const coarse = sprayLayout(inputs.renderDims, device.limits.maxStorageBufferBindingSize).coarse;
    const info = await device.createShaderModule({ code: traceSource(inputs.library, coarse, inputs.particles.grid) }).getCompilationInfo();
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
    this.spray.encode(enc, this.renderer.pathTraceInputs().whitewaterActive, this.settings.loneSpray);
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
        { binding: 22, resource: { buffer: this.wet.wet } },
      );
      this.group = d.createBindGroup({ layout: this.trace.getBindGroupLayout(0), entries, label: "liquid path trace" });
    }
    const s = this.settings;
    const u = new Float32Array(52 + 4 + 12 * MAX_LAMPS);
    u.set([s.aperture, s.focus, s.bounces, 0], 0);
    u.set([width, height, seed, s.clamp], 4);
    u.set([s.sunScale, Math.cos((s.sunRadius * Math.PI) / 180), s.shutter * frameInterval, s.interfaces], 8);
    u.set([s.ior, s.deep, s.foamDensity, s.foamAlbedo], 12);
    u.set([s.foamG, s.reflectShare, this.featOn ? 1 : 0, s.seaDetail], 16);
    u.set([s.sprayDensity, s.sprayAlbedo, s.sprayG, s.caustics ? 1 : 0], 20);
    u.set([...s.murkColor, s.murk], 24);
    u.set([s.murkDepth, s.blobMist, s.mistWeight, s.sprayFloor], 28);
    u.set([s.seaFoam, s.sprayBreakup, s.mist, s.rain], 32);
    u.set([s.foamInAir, s.foamDeep, s.sprayInWater, 0], 36);
    u.set([s.aeration, s.aerationAlbedo, s.aerationThin, s.aerationSpeed], 40);
    u.set([s.aerationCrest, s.wetHistory, s.multiScatter, 0], 44);
    u.set([s.foamLace, s.foamSolid, s.laceScale, s.laceMin], 48);
    const lamps = this.lamps.slice(0, MAX_LAMPS);
    u[52] = lamps.length;
    lamps.forEach((l, k) => {
      u.set([...l.at, l.beam], 56 + 4 * k);
      u.set([...l.face, 0], 56 + 4 * MAX_LAMPS + 4 * k);
      u.set([...l.colour, 0], 56 + 8 * MAX_LAMPS + 4 * k);
    });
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
