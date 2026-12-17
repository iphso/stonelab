// Fire volume rendering: blackbody emission + soot absorption/scattering, ray marched.
//
// Per frame, compute:
//   pack   q (T, fuel, smoke, reaction) -> a 3D rgba16float texture, so the march gets
//          hardware trilinear filtering
//   fire light  the emission summed into ~12-across clusters, then gathered as sum P / r^2 into a
//          quarter-res fluence volume (smoke, the ball) and a ground light map reaching well past
//          the box -- the light the flames throw on their own smoke (what makes smoke over a fire
//          glow orange from below), on the ground and on solids, falling off as light does
//   light  per half-res cell, transmittance toward the sun through the smoke (self-shadowing)
// then one fullscreen fragment pass: ray-box march with jittered start, emission
//   E = B(T) * (flame + soot) * intensity  (+ a blue chemiluminescent term at the reaction zone)
// where B is the blackbody table (core/blackbody.ts), soot scattering lit by sun x shadow, glow
// and sky, a ground plane lit by the glow with smoke shadows, and heat haze bending what is seen
// through hot air. Output is linear HDR into core's HdrPost (bloom + AgX).
import { MAX_BEDS, packBeds, WORLD_WGSL } from "@stonelab/physics/fire/world-ground";
import { computePipeline, renderPipeline } from "@stonelab/physics/stack/pipelines";
import { blackbodyLut } from "../post/blackbody.js";
import { gridWgsl, type Grid } from "@stonelab/physics/grid/grid";
import { multiply, type Mat4, type TimestampProfiler } from "webgpu-compute-kit";
import type { FireSolver } from "@stonelab/physics/fire/solver";
import type { FireSim } from "@stonelab/physics/fire/sim";
import { SparksDraw } from "./sparks-draw.js";
import { SprayDraw } from "./spray-draw.js";
import { FuelRenderer } from "./fuel-render.js";
import { inverted, translated, type HostCompositor, type HostFrame } from "../host.js";

export interface Look {
  /** Emission intensity multiplier. */
  intensity: number;
  /** Blackbody dynamic-range compression (1 = physical). */
  gamma: number;
  /** Chromatic adaptation white point (K); see blackbody.ts. */
  whitePoint: number;
  /** Extinction per unit smoke (1/m). */
  smokeDensity: number;
  smokeAlbedo: number;
  /** Visible flame without soot (pure gas emission). */
  flameBase: number;
  /** Extra emission per unit soot (Kirchhoff: absorbers emit). */
  sootEmission: number;
  blueCore: number;
  glow: number;
  /** Extinction of condensed steam (1/m per kg/m^3 of liquid water). */
  mist: number;
  /** Relative humidity of the air (0..1): how readily steam condenses into visible mist. */
  humidity: number;
  /** What the fourth channel holds: "steam" (condenses to white mist as it cools) or "dust" (a dry scene's
   * brick and mortar dust: all of it seen, at `mist` extinction per kg/m^3, the path tracer's `dustAlbedo`). */
  vapour: "steam" | "dust";
  haze: number;
  sunIntensity: number;
  sunDirection: [number, number, number];
  sky: "night" | "dusk" | "day";
  /** A host's own sky light (linear, its units), in place of the `sky` preset: what lights the
   * smoke and the fuel, so they sit in the host's light. */
  skyColors?: SkyColors;
  ground: boolean;
  /** Ray-march step in cells. */
  step: number;
  /** Multiple scattering in smoke and mist (Wrenninge octaves; 0 = single scattering). */
  multiScatter: number;
  /** How much smoke above shades the sky light reaching smoke under it (0 = none). */
  skyOcclusion: number;
  /** Flame detail below the cells (0 = none): the temperature the flame mask sees is perturbed by rising,
   * upward-stretched turbulence by up to this share of its excess over ambient -- a hot layer the cells hold as
   * one smooth sheet breaks into tongues and gaps (the cells' mean kept, about). World-anchored: a window and its
   * nested child show the same tongues. */
  detail?: number;
}

export const DEFAULT_LOOK: Look = {
  intensity: 3,
  gamma: 0.45,
  whitePoint: 3200,
  smokeDensity: 2.2,
  smokeAlbedo: 0.55,
  flameBase: 1.0,
  sootEmission: 0.6,
  blueCore: 0.12,
  glow: 1.0,
  mist: 150,
  humidity: 0.7,
  vapour: "steam",
  haze: 1.0,
  sunIntensity: 0.6,
  sunDirection: [0.5, 0.75, 0.35],
  sky: "night",
  ground: true,
  step: 0.8,
  multiScatter: 1,
  skyOcclusion: 1,
  detail: 0.5,
};

export interface SkyColors {
  zenith: readonly [number, number, number];
  horizon: readonly [number, number, number];
  /** Sun colour x intensity (multiplied by Look.sunIntensity). */
  sun: readonly [number, number, number];
  ground: readonly [number, number, number];
}

/** The fire's light as one source (FireRenderer.fireLight): power-weighted centre (world m) and
 * radiant intensity (emission x volume, the march's units: irradiance at r is intensity / r^2). */
export interface FireLight {
  position: [number, number, number];
  intensity: [number, number, number];
  /** Spread of the emitting gas around the centre (m, rms). */
  radius: number;
}

const SKIES = {
  night: { zenith: [0.00004, 0.00006, 0.00014], horizon: [0.00016, 0.00018, 0.00028], sun: [0.01, 0.012, 0.018], ground: [0.16, 0.15, 0.14] },
  dusk: { zenith: [0.05, 0.08, 0.2], horizon: [0.6, 0.32, 0.18], sun: [1.6, 0.9, 0.5], ground: [0.22, 0.2, 0.18] },
  day: { zenith: [0.25, 0.42, 0.85], horizon: [0.75, 0.82, 0.92], sun: [3.0, 2.85, 2.6], ground: [0.32, 0.3, 0.27] },
} as const;

const GLOW_DOWN = 4;
/** Fire-light clusters per axis across the box's width (the cluster block size follows). */
const CLUSTERS_ACROSS = 12;
const GROUND_MAP = 128;
const LIGHT_DOWN = 2;
const WG3 = 4;

function packSource(grid: Grid): string {
  return `${gridWgsl(grid)}
@group(0) @binding(0) var<storage, read> q: array<vec4f>;
@group(0) @binding(1) var vol: texture_storage_3d<rgba16float, write>;
@group(0) @binding(2) var<storage, read> reaction: array<vec2f>;
@group(0) @binding(3) var<storage, read> flags: array<u32>;
@compute @workgroup_size(${WG3}, ${WG3}, ${WG3})
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (any(gid >= vec3u(DIMS))) { return; }
  // the renderer's view of a cell: T, steam, smoke, reaction (fuel itself is invisible)
  var c = vec3i(gid);
  // a solid cell (terrain under the floor, an object) takes the gas of the first open cell above it: the
  // filter then runs on into the ground, and the host's depth cuts it at the true surface -- with the solid's
  // own (cold, clear) values the gas stopped at the floor's staircase of whole cells, drawn as blocky steps
  for (var k = 0; k < 8 && ((flags[cellIndex(c)] >> 8u) & 255u) != 0u && c.y + 1 < DIMS.y; k++) { c.y = c.y + 1; }
  let i = cellIndex(c);
  let s = q[i];
  textureStore(vol, gid, vec4f(s.x, s.w, s.z, reaction[i].x));
}`;
}

export /** The fuel bed per ground column -> a 2D texture the ground shader filters. */
function groundPackSource(nx: number, nz: number): string {
  return `
@group(0) @binding(0) var<storage, read> ground: array<vec4f>;
@group(0) @binding(1) var bedOut: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= ${nx}u || gid.y >= ${nz}u) { return; }
  textureStore(bedOut, gid.xy, ground[gid.x + ${nx}u * gid.y]);
}`;
}

export const LUT_WGSL = /* wgsl */ `
struct Lut { minK: f32, maxK: f32, gamma: f32, size: f32 }
fn blackbody(T: f32) -> vec3f {
  let x = clamp((T - lutInfo.minK) / (lutInfo.maxK - lutInfo.minK), 0.0, 1.0) * (lutInfo.size - 1.0);
  let i = u32(floor(x));
  let a = lut[i];
  let b = lut[min(i + 1u, u32(lutInfo.size) - 1u)];
  let e = mix(a, b, fract(x));
  return e.rgb * exp2(e.a * lutInfo.gamma);
}
`;

/** Shared render uniforms (compute and fragment). */
export const VIEW_WGSL = /* wgsl */ `
struct View {
  invViewProj: mat4x4f,
  eye: vec4f,          // xyz, time
  boxSize: vec4f,      // m xyz, dx
  sunDir: vec4f,       // xyz, sun intensity
  sunColor: vec4f,     // rgb, frame
  skyZenith: vec4f,    // rgb, ground on/off
  skyHorizon: vec4f,   // rgb, step (cells)
  groundColor: vec4f,  // rgb, haze
  emit: vec4f,         // intensity, flameBase, sootEmission, blueCore
  smoke: vec4f,        // density, albedo, glow, ambient T
  res: vec4f,          // render width, height, light softening radius (m), mist extinction per kg/m^3
  obstacle: vec4f,     // centre (m), radius (m; 0 = none)
  groundMap: vec4f,    // ground light map centre xz, extent (m), relative humidity
  scatter: vec4f,      // multiple-scattering strength, sky occlusion, matte (1: volume only, alpha = opacity; 2: also cut by a host's depth), far depth (1, or 0 reversed-Z)
  origin: vec4f,       // the window's corner in the world (m): volumes are sampled at p - origin
  nestLo: vec4f,       // a nested window's box (window coordinates, m), role: 0 none, 1 this is its parent, 2 this is it
  nestHi: vec4f,       // ... its far corner, and the rim it crossfades over (m)
  detail: vec4f,       // the window's corner in the world, wrapped (m: noise coordinates), flame detail amplitude
}
// a nested child's share of the medium at p (its rim fades it in over its sides and top); the parent takes the rest
fn nestWeight(p: vec3f) -> f32 {
  if (V.nestLo.w < 0.5) { return 1.0; }
  let d = min(min(min(p.x - V.nestLo.x, V.nestHi.x - p.x), min(p.z - V.nestLo.z, V.nestHi.z - p.z)), V.nestHi.y - p.y);
  let w = smoothstep(0.0, V.nestHi.w, d) * step(V.nestLo.y, p.y);
  return select(w, 1.0 - w, V.nestLo.w < 1.5);
}
`;

/** Visible mist: the water vapour beyond what air at temperature T can hold (saturation
 * vapour density from the Magnus formula), as fog droplets with extinction ~150 m^-1 per
 * kg/m^3 of liquid water (Mie, ~10 um droplets). Steam over a fire is invisible while hot and
 * turns white as it cools -- the same thing a kettle does. */
export const MIST_WGSL = /* wgsl */ `
fn saturationDensity(T: f32) -> f32 {
  let c = T - 273.15;
  return 610.94 * exp(17.625 * c / (c + 243.04)) / (461.5 * T);
}
// the air already holds some water (relative humidity in V.groundMap.w, as a fraction of
// saturation at the ambient temperature V.smoke.w); steam adds to it. A negative humidity marks the
// channel as dust (vapour "dust"): all of it is seen, hot or cold.
fn mistAt(steam: f32, T: f32) -> f32 {
  if (V.groundMap.w < 0.0) { return max(steam, 0.0); }
  return max(steam + V.groundMap.w * saturationDensity(V.smoke.w) - saturationDensity(T), 0.0);
}
`;

/** A cell's emitted radiance per metre (the march's emission term), shared by the march and
 * the fire-light passes so the light the fire throws matches what is drawn. */
export const EMISSION_WGSL = /* wgsl */ `
fn emission(s: vec4f) -> vec3f {
  let Ta = V.smoke.w;
  let flame = smoothstep(Ta + 450.0, Ta + 1100.0, s.x);
  var e = vec3f(0.0);
  if (flame > 0.0) { e = blackbody(s.x) * flame * (V.emit.y + V.emit.z * min(max(s.z, 0.0), 2.0)); }
  // chemiluminescence (CH*/C2*): blue where fuel is reacting and the gas is not yet hot enough
  // for the soot's blackbody glow to swamp it -- the base of a flame, not its body
  let blue = V.emit.w * min(s.w, 4.0) * (1.0 - smoothstep(Ta + 450.0, Ta + 800.0, s.x)) * (1.0 - smoothstep(0.05, 0.4, s.z));
  return (e + vec3f(0.1, 0.25, 1.0) * blue * 0.12) * V.emit.x;
}
`;

/** Fire light, step 1: the emission summed into clusters (blocks of BLOCK^3 cells), each with
 * its power-weighted centroid; clusters that emit are appended to a compact list. */
function clusterSource(grid: Grid, block: number, cl: [number, number, number]): string {
  // one workgroup per cluster: 64 threads stride over its block^3 cells, then sum in shared
  // memory (a thread per cluster walking thousands of cells serially was 2 ms a frame)
  void cl;
  return `${gridWgsl(grid)}${VIEW_WGSL}${LUT_WGSL}${EMISSION_WGSL}
@group(0) @binding(0) var<uniform> V: View;
@group(0) @binding(1) var<uniform> lutInfo: Lut;
@group(0) @binding(2) var<storage, read> lut: array<vec4f>;
@group(0) @binding(3) var vol: texture_3d<f32>;
@group(0) @binding(4) var<storage, read_write> clusters: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> counter: array<atomic<u32>>;
var<workgroup> sp: array<vec3f, 64>;
var<workgroup> sc: array<vec3f, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  var power = vec3f(0.0);
  var centroid = vec3f(0.0);
  for (var t = li; t < ${block ** 3}u; t = t + 64u) {
    let c = vec3i(wid * ${block}u + vec3u(t % ${block}u, (t / ${block}u) % ${block}u, t / ${block * block}u));
    if (!inGrid(c)) { continue; }
    // the packed volume (T, steam, smoke, reaction): what the march and the path tracer emit from,
    // so the fire's light matches what is drawn (and a render cache replay, which has no solver
    // fields, lights the same)
    let s = textureLoad(vol, c, 0);
    // (cold, clear air emits nothing: skip the lookup)
    if (s.x < V.smoke.w + 150.0) { continue; }
    let e = emission(s);
    power = power + e;
    centroid = centroid + (e.r + e.g + e.b) * (vec3f(c) + 0.5);
  }
  sp[li] = power;
  sc[li] = centroid;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (li < s) { sp[li] = sp[li] + sp[li + s]; sc[li] = sc[li] + sc[li + s]; }
    workgroupBarrier();
  }
  if (li != 0u) { return; }
  let p = sp[0];
  let w = p.r + p.g + p.b;
  if (w < 1e-3) { return; }
  let dx = V.boxSize.w;
  let idx = atomicAdd(&counter[0], 1u);
  clusters[2u * idx] = vec4f(sc[0] / w * dx, 0.0);
  clusters[2u * idx + 1u] = vec4f(p * dx * dx * dx, 0.0);
}`;
}

/** Fire light, as one source for a host's lights (FireRenderer.fireLight): total intensity,
 * centroid and spread of the clusters. One workgroup. */
function lightSummarySource(maxClusters: number): string {
  return `
@group(0) @binding(0) var<storage, read> clusters: array<vec4f>;
@group(0) @binding(1) var<storage, read> counter: array<u32>;
@group(0) @binding(2) var<storage, read_write> summary: array<vec4f>;
var<workgroup> sp: array<vec3f, 64>;
var<workgroup> sc: array<vec4f, 64>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) li: u32) {
  let n = min(counter[0], ${maxClusters}u);
  var p = vec3f(0.0);
  var c = vec4f(0.0);
  for (var i = li; i < n; i = i + 64u) {
    let x = clusters[2u * i].xyz;
    let e = clusters[2u * i + 1u].rgb;
    let w = e.r + e.g + e.b;
    p = p + e;
    c = c + vec4f(x * w, dot(x, x) * w);
  }
  sp[li] = p;
  sc[li] = c;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (li < s) { sp[li] = sp[li] + sp[li + s]; sc[li] = sc[li] + sc[li + s]; }
    workgroupBarrier();
  }
  if (li != 0u) { return; }
  let w = max(sp[0].r + sp[0].g + sp[0].b, 1e-12);
  let m = sc[0].xyz / w;
  summary[0] = vec4f(m, sqrt(max(sc[0].w / w - dot(m, m), 0.0)));
  summary[1] = vec4f(sp[0], f32(n));
}`;
}

const CLUSTER_SUM_WGSL = /* wgsl */ `
const TILE = 64u;
var<workgroup> tile: array<vec4f, 128>;
/** sum over clusters of power * kernel(position): the fire's light at x, in tiles of 64
 * clusters through workgroup memory. kernel(d, r2e) gets the offset and the softened r^2. */
fn gatherFire(x: vec3f, li: u32, inside: bool, soft2: f32, cosine: bool) -> vec3f {
  let n = min(counter[0], ${"MAXC"}u);
  var sum = vec3f(0.0);
  for (var base = 0u; base < n; base = base + TILE) {
    workgroupBarrier();
    if (base + li < n) {
      tile[2u * li] = clusters[2u * (base + li)];
      tile[2u * li + 1u] = clusters[2u * (base + li) + 1u];
    }
    workgroupBarrier();
    let m = min(TILE, n - base);
    if (inside) {
      for (var i = 0u; i < m; i = i + 1u) {
        let d = tile[2u * i].xyz - x;
        let r2 = dot(d, d) + soft2;
        var k = 1.0 / r2;
        if (cosine) { k = max(d.y, 0.0) / (r2 * sqrt(r2)); }
        sum = sum + tile[2u * i + 1u].rgb * k;
      }
    }
  }
  return sum;
}
`;

/** Fire light, step 2: fluence F(x) = sum P / r^2 at quarter-res points (smoke, the ball). */
function irradianceSource(low: [number, number, number], maxClusters: number): string {
  return `${VIEW_WGSL}
@group(0) @binding(0) var<uniform> V: View;
@group(0) @binding(1) var<storage, read> clusters: array<vec4f>;
@group(0) @binding(2) var<storage, read> counter: array<u32>;
@group(0) @binding(3) var irrOut: texture_storage_3d<rgba16float, write>;
${CLUSTER_SUM_WGSL.replace("MAXC", String(maxClusters))}
const LOW = vec3u(${low[0]}u, ${low[1]}u, ${low[2]}u);
@compute @workgroup_size(${WG3}, ${WG3}, ${WG3})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) li: u32) {
  let inside = all(gid < LOW);
  let x = (vec3f(gid) + 0.5) / vec3f(LOW) * V.boxSize.xyz;
  let soft = V.res.z;
  let f = gatherFire(x, li, inside, soft * soft, false);
  if (inside) { textureStore(irrOut, gid, vec4f(f, 0.0)); }
}`;
}

/** Fire light, step 3: irradiance on the ground (cosine-weighted) over a map reaching well
 * past the box, so the lit patch has no box-shaped edge. */
function groundLightSource(size: number, maxClusters: number): string {
  return `${VIEW_WGSL}
@group(0) @binding(0) var<uniform> V: View;
@group(0) @binding(1) var<storage, read> clusters: array<vec4f>;
@group(0) @binding(2) var<storage, read> counter: array<u32>;
@group(0) @binding(3) var groundOut: texture_storage_2d<rgba16float, write>;
${CLUSTER_SUM_WGSL.replace("MAXC", String(maxClusters))}
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) li: u32) {
  let inside = all(gid.xy < vec2u(${size}u));
  let uv = (vec2f(gid.xy) + 0.5) / ${size}.0;
  let xz = V.groundMap.xy + (uv - 0.5) * V.groundMap.z;
  let soft = V.res.z;
  let e = gatherFire(vec3f(xz.x, 0.0, xz.y), li, inside, soft * soft, true);
  if (inside) { textureStore(groundOut, gid.xy, vec4f(e, 0.0)); }
}`;
}

function lightSource(lowL: [number, number, number]): string {
  return `${VIEW_WGSL}${MIST_WGSL}
@group(0) @binding(0) var<uniform> V: View;
@group(0) @binding(1) var vol: texture_3d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var lightOut: texture_storage_3d<rgba16float, write>;
const LOW = vec3u(${lowL[0]}u, ${lowL[1]}u, ${lowL[2]}u);
@compute @workgroup_size(${WG3}, ${WG3}, ${WG3})
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (any(gid >= LOW)) { return; }
  let uvw0 = (vec3f(gid) + 0.5) / vec3f(LOW);
  let dir = normalize(V.sunDir.xyz);
  let stepM = V.boxSize.w * 1.5;
  let stepUvw = dir * stepM / V.boxSize.xyz;
  var tau = 0.0;
  var uvw = uvw0 + stepUvw * 0.5;
  for (var i = 0; i < 96; i = i + 1) {
    if (any(uvw < vec3f(0.0)) || any(uvw > vec3f(1.0))) { break; }
    let sv = textureSampleLevel(vol, samp, uvw, 0.0);
    tau = tau + (sv.z * V.smoke.x + mistAt(sv.y, sv.x) * V.res.w) * stepM;
    if (tau > 8.0) { break; }
    uvw = uvw + stepUvw;
  }
  // straight up, for the sky light (smoke above shades the smoke under it)
  let upStep = vec3f(0.0, stepM / V.boxSize.y, 0.0);
  var tauUp = 0.0;
  uvw = uvw0 + upStep * 0.5;
  for (var i = 0; i < 96; i = i + 1) {
    if (uvw.y > 1.0) { break; }
    let sv = textureSampleLevel(vol, samp, uvw, 0.0);
    tauUp = tauUp + (sv.z * V.smoke.x + mistAt(sv.y, sv.x) * V.res.w) * stepM;
    if (tauUp > 8.0) { break; }
    uvw = uvw + upStep;
  }
  // r: sun transmittance (for surfaces), g: optical depth to the sun, b: optical depth up
  textureStore(lightOut, gid, vec4f(exp(-tau), min(tau, 8.0), min(tauUp, 8.0), 0.0));
}`;
}

/** The smoke's shadow on the ground, for a host's own surfaces: per texel of the window's footprint,
 * the sun's transmittance (the light volume) just above the terrain there. */
function groundShadowSource(size: number, nx: number, nz: number): string {
  return `${VIEW_WGSL}
@group(0) @binding(0) var<uniform> V: View;
@group(0) @binding(1) var lightTex: texture_3d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var<storage, read> floorH: array<f32>;
@group(0) @binding(4) var out: texture_storage_2d<rgba8unorm, write>;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= ${size}u || g.y >= ${size}u) { return; }
  let uv = (vec2f(g.xy) + 0.5) / ${size}.0;
  let col = vec2u(min(uv * vec2f(${nx}.0, ${nz}.0), vec2f(${nx - 1}.0, ${nz - 1}.0)));
  let y = floorH[col.x + ${nx}u * col.y] + 2.0 * V.boxSize.w;
  let t = textureSampleLevel(lightTex, samp, vec3f(uv.x, y / V.boxSize.y, uv.y), 0.0).r;
  // (fades to none at the footprint's edge, where the shadow would be cut off by the window)
  let edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
  textureStore(out, g.xy, vec4f(mix(1.0, t, smoothstep(0.0, 0.08, edge)), 0.0, 0.0, 1.0));
}`;
}

/** The march's helpers, shared with the path tracer (pathtrace/fire.ts): the sky, the tricubic sample of
 * \`vol\`, the phase function and the sub-cell detail. Needs \`V: View\`, \`vol\` and \`samp\` bound. */
export const MARCH_LIB_WGSL = /* wgsl */ `
fn sky(d: vec3f) -> vec3f {
  let h = clamp(d.y, -1.0, 1.0);
  var c = mix(V.skyHorizon.rgb, V.skyZenith.rgb, pow(max(h, 0.0), 0.5));
  let s = max(dot(d, normalize(V.sunDir.xyz)), 0.0);
  c = c + V.sunColor.rgb * V.sunDir.w * (pow(s, 600.0) * 30.0 + pow(s, 8.0) * 0.08);
  return c;
}

/** Tricubic B-spline sample of the volume from 8 trilinear fetches (Sigg & Hadwiger, "Fast
 * Third-Order Texture Filtering", GPU Gems 2 ch. 20). C2-smooth: no cell-shaped ribbing where
 * a sharp threshold (the flame's T mask) cuts through a trilinear field. */
fn sampleTricubic(uvw: vec3f) -> vec4f {
  let size = vec3f(textureDimensions(vol));
  let coord = uvw * size - 0.5;
  let f = fract(coord);
  let i = coord - f;
  let f2 = f * f;
  let f3 = f2 * f;
  let w0 = (1.0 / 6.0) * (-f3 + 3.0 * f2 - 3.0 * f + 1.0);
  let w1 = (1.0 / 6.0) * (3.0 * f3 - 6.0 * f2 + 4.0);
  let w2 = (1.0 / 6.0) * (-3.0 * f3 + 3.0 * f2 + 3.0 * f + 1.0);
  let w3 = (1.0 / 6.0) * f3;
  let g0 = w0 + w1;
  let g1 = w2 + w3;
  let h0 = (i - 0.5 + w1 / g0) / size;
  let h1 = (i + 1.5 + w3 / g1) / size;
  let a = mix(textureSampleLevel(vol, samp, vec3f(h1.x, h0.y, h0.z), 0.0), textureSampleLevel(vol, samp, vec3f(h0.x, h0.y, h0.z), 0.0), g0.x);
  let b = mix(textureSampleLevel(vol, samp, vec3f(h1.x, h1.y, h0.z), 0.0), textureSampleLevel(vol, samp, vec3f(h0.x, h1.y, h0.z), 0.0), g0.x);
  let c = mix(textureSampleLevel(vol, samp, vec3f(h1.x, h0.y, h1.z), 0.0), textureSampleLevel(vol, samp, vec3f(h0.x, h0.y, h1.z), 0.0), g0.x);
  let d = mix(textureSampleLevel(vol, samp, vec3f(h1.x, h1.y, h1.z), 0.0), textureSampleLevel(vol, samp, vec3f(h0.x, h1.y, h1.z), 0.0), g0.x);
  return mix(mix(d, c, g0.y), mix(b, a, g0.y), g0.z);
}

fn ign(p: vec2f) -> f32 { return fract(52.9829189 * fract(dot(p, vec2f(0.06711056, 0.00583715)))); }
fn hgPhase(c: f32, g: f32) -> f32 { let g2 = g * g; return (1.0 - g2) / (12.566 * pow(1.0 + g2 - 2.0 * g * c, 1.5)); }

// integer hash of a lattice point (p must hold whole numbers): exact, so the cells either side of a
// lattice face agree on its corners. The sin-based hash this replaces did not on the GPU (its large
// arguments lose precision differently per expression), which drew the faces as seams.
fn hash3(p: vec3f) -> f32 {
  let q = bitcast<vec3u>(vec3i(p));
  var h = (q.x * 1597334677u) ^ (q.y * 3812015801u) ^ (q.z * 2798796415u);
  h = (h ^ (h >> 16u)) * 0x45d9f3bu;
  h = (h ^ (h >> 16u)) * 0x45d9f3bu;
  h = h ^ (h >> 16u);
  return f32(h >> 8u) / 16777216.0;
}
fn vnoise(p: vec3f) -> f32 {
  let i = floor(p); let f = fract(p); let u = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(hash3(i), hash3(i + vec3f(1, 0, 0)), u.x), mix(hash3(i + vec3f(0, 1, 0)), hash3(i + vec3f(1, 1, 0)), u.x), u.y),
             mix(mix(hash3(i + vec3f(0, 0, 1)), hash3(i + vec3f(1, 0, 1)), u.x), mix(hash3(i + vec3f(0, 1, 1)), hash3(i + vec3f(1, 1, 1)), u.x), u.y), u.z);
}

/** L3, flame detail below the cells: T as the flame mask sees it at p (window m), t along the ray. Rising
 * turbulence stretched upward (tongues ~20 cm across, ~50 cm tall, climbing ~1.5 m/s) moves T by up to
 * V.detail.w of its excess over ambient; the finer octave fades with distance before it can shimmer. */
fn flameDetail(p: vec3f, T: f32, t: f32) -> f32 {
  let a = V.detail.w;
  let ex = T - V.smoke.w;
  if (a <= 0.0 || ex <= 0.0) { return T; }
  let w = p + V.detail.xyz;
  let tm = V.eye.w;
  let q = vec3f(w.x * 5.0, w.y * 2.0 - tm * 3.0, w.z * 5.0);
  let n1 = vnoise(q + vec3f(0.0, 0.0, tm * 0.3));
  let n2 = vnoise(q * 2.3 + vec3f(31.0, -tm * 2.0, 17.0));
  let far = 1.0 / (1.0 + t * t / 400.0);
  let n = (n1 - 0.5) * 2.0 * 0.7 + (n2 - 0.5) * 2.0 * 0.45 * far;
  return T + a * ex * n;
}
/** L3 for smoke: its density at p broken into wisps (a multiplier about 1, slower and larger than the flames'),
 * so a thin layer the cells hold as one flat sheet -- smoke over burnt ground -- reads as drifting wisps. */
fn smokeDetail(p: vec3f, t: f32) -> f32 {
  let a = V.detail.w;
  if (a <= 0.0) { return 1.0; }
  let w = p + V.detail.xyz;
  let tm = V.eye.w;
  let q = vec3f(w.x * 2.2, w.y * 1.4 - tm * 0.6, w.z * 2.2);
  let n = (vnoise(q) - 0.5) * 2.0 + (vnoise(q * 2.7 + vec3f(5.0, tm * 0.4, 9.0)) - 0.5) * 1.0 / (1.0 + t * t / 400.0);
  return max(1.0 + 1.2 * a * n, 0.0);
}

`;

function marchSource(): string {
  return `${VIEW_WGSL}${LUT_WGSL}
@group(0) @binding(0) var<uniform> V: View;
@group(0) @binding(1) var<uniform> lutInfo: Lut;
@group(0) @binding(2) var<storage, read> lut: array<vec4f>;
@group(0) @binding(3) var vol: texture_3d<f32>;
@group(0) @binding(4) var fluenceTex: texture_3d<f32>;
@group(0) @binding(5) var lightTex: texture_3d<f32>;
@group(0) @binding(6) var samp: sampler;
@group(0) @binding(7) var groundTex: texture_2d<f32>;
@group(0) @binding(8) var bedTex: texture_2d<f32>;
@group(0) @binding(9) var coreTex: texture_2d<f32>;
// the fuel's geometry (fuel-render.ts), drawn first: colour (alpha = covered) and depth
@group(0) @binding(10) var fuelColor: texture_2d<f32>;
@group(0) @binding(11) var fuelDepth: texture_depth_2d;
// the world's ground beyond the window (world-ground.ts)
@group(0) @binding(12) var<uniform> beds: Beds;
@group(0) @binding(13) var<storage, read> world: array<vec4f>;
${WORLD_WGSL}
${EMISSION_WGSL}${MIST_WGSL}

struct VsOut { @builtin(position) pos: vec4f, @location(0) ndc: vec2f }
@vertex fn vs(@builtin(vertex_index) i: u32) -> VsOut {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
  var o: VsOut;
  o.pos = vec4f(p, 0.0, 1.0);
  o.ndc = p;
  return o;
}

${MARCH_LIB_WGSL}
/** The fire's fluence at p (sum of P / r^2 over the emitting clusters), inside the box. */
fn fluenceAt(p: vec3f) -> vec3f {
  return textureSampleLevel(fluenceTex, samp, clamp(p / V.boxSize.xyz, vec3f(0.0), vec3f(1.0)), 0.0).rgb;
}
/** Irradiance the fire puts on the ground at xz (cosine-weighted), from the ground light map. */
fn groundFire(xz: vec2f) -> vec3f {
  let uv = (xz - V.groundMap.xy) / V.groundMap.z + 0.5;
  let edge = smoothstep(0.0, 0.08, min(min(uv.x, uv.y), min(1.0 - uv.x, 1.0 - uv.y)));
  return textureSampleLevel(groundTex, samp, clamp(uv, vec2f(0.0), vec2f(1.0)), 0.0).rgb * edge;
}

fn groundShade(p: vec3f, dist: f32) -> vec3f {
  // (p in window coordinates; the earth's texture is the world's, so it stays put when the
  // window moves.) Packed earth with a little variation; the finer octaves fade with distance
  // before they can alias into shimmering ripples
  let pw = p + V.origin.xyz;
  let n = 0.5 + (vnoise(pw * 0.7) - 0.5) * 0.7 + (vnoise(pw * 3.0) - 0.5) * 0.5 / (1.0 + 0.15 * dist * dist) + (vnoise(pw * 11.0) - 0.5) * 0.35 / (1.0 + 2.0 * dist * dist);
  var albedo = V.groundColor.rgb * (0.7 + 0.5 * n);
  let uvw = p / V.boxSize.xyz;
  var shadow = 1.0;
  if (all(uvw.xz >= vec2f(0.0)) && all(uvw.xz <= vec2f(1.0))) {
    shadow = textureSampleLevel(lightTex, samp, vec3f(uvw.x, 0.01, uvw.z), 0.0).r;
  }
  // the fuel bed: grass or wood where there is fuel, charring black as it heats, grey ash where
  // it has burnt away, darker where wet -- and the embers glowing at the bed's own temperature
  var ember = vec3f(0.0);
  if (all(uvw.xz >= vec2f(0.0)) && all(uvw.xz <= vec2f(1.0))) {
    let b = textureSampleLevel(bedTex, samp, uvw.xz, 0.0);
    let cr = textureSampleLevel(coreTex, samp, uvw.xz, 0.0);
    let water = b.x;
    let Tb = b.y;
    let load = b.z;
    let laid = b.w;
    if (laid > 0.0) {
      let grass = cr.w > 0.5 && cr.w < 1.5;
      // under the fuel: litter and earth, charring as it heats; ash where it has burnt away
      let litter = select(vec3f(0.13, 0.09, 0.06), vec3f(0.3, 0.26, 0.13), grass) * (0.75 + 0.5 * n);
      let ash = vec3f(0.42, 0.41, 0.39) * (0.8 + 0.4 * n);
      let charCol = vec3f(0.025, 0.022, 0.02);
      let left = clamp(load / laid, 0.0, 1.0);
      let charred = smoothstep(480.0, 750.0, Tb);
      let bedCol = mix(mix(ash, charCol, 0.4 * n), mix(litter, charCol, charred), left);
      albedo = mix(albedo, bedCol, smoothstep(0.0, 0.05, laid));
      // embers: blackbody at the bed's own temperature, patchy and breathing
      let flick = 0.55 + 0.45 * vnoise(vec3f(pw.xz * 9.0, V.eye.w * 1.5));
      ember = blackbody(max(Tb, 600.0)) * smoothstep(750.0, 1150.0, Tb) * V.emit.x * 0.12 * flick * (0.3 + 0.7 * vnoise(pw * 25.0)) * (0.3 + 0.7 * left);
    }
    albedo = albedo * mix(1.0, 0.45, clamp(water / 0.3, 0.0, 1.0));
  } else {
    // beyond the window: the scene's beds as laid, or as the fire left them (the ground memory)
    let bed = worldBed(pw.xz);
    if (bed.w > 0.0) {
      let grass = u32(bed.x + 0.5) == 1u;
      let litter = select(vec3f(0.13, 0.09, 0.06), vec3f(0.3, 0.26, 0.13), grass) * (0.75 + 0.5 * n);
      let m = worldAt(pw.xz);
      let ash = vec3f(0.42, 0.41, 0.39) * (0.8 + 0.4 * n);
      let charCol = vec3f(0.025, 0.022, 0.02);
      let left = 1.0 - m.x * m.w;
      let bedCol = mix(mix(ash, charCol, 0.4 * n), mix(litter, charCol, m.y * m.w), left);
      albedo = mix(albedo, bedCol, 0.95) * mix(1.0, 0.45, m.z * m.w);
    }
  }
  let sunN = max(normalize(V.sunDir.xyz).y, 0.0);
  var lit = 3.14159 * (V.sunColor.rgb * V.sunDir.w * sunN * shadow + V.skyZenith.rgb * 2.0) + V.smoke.z * groundFire(p.xz);
  // albedo / pi turns irradiance into radiance (Lambertian)
  return albedo * lit * 0.31831 + ember;
}

@fragment fn fs(in: VsOut) -> @location(0) vec4f {
  // (a point between the planes, so either depth convention -- reversed-Z hosts -- gives the ray)
  let mid = V.invViewProj * vec4f(in.ndc, 0.5, 1.0);
  // the march works in the window's own coordinates (its volumes start at its corner)
  let ro = V.eye.xyz - V.origin.xyz;
  var rd = normalize(mid.xyz / mid.w - V.eye.xyz);

  // ground plane y = 0
  var tGround = 1e30;
  if (V.skyZenith.w > 0.5 && rd.y < 0.0) { tGround = -ro.y / rd.y; }

  // ray / box
  let inv = 1.0 / rd;
  let t0 = (vec3f(0.0) - ro) * inv;
  let t1 = (V.boxSize.xyz - ro) * inv;
  let tmin = min(t0, t1);
  let tmax = max(t0, t1);
  var tEnter = max(max(max(tmin.x, tmin.y), tmin.z), 0.0);
  // the obstacle: a ball of dark stone, opaque
  var tBall = 1e30;
  if (V.obstacle.w > 0.0) {
    let oc = ro - (V.obstacle.xyz - V.origin.xyz);
    let b = dot(oc, rd);
    let h = b * b - (dot(oc, oc) - V.obstacle.w * V.obstacle.w);
    if (h > 0.0) { let tb = -b - sqrt(h); if (tb > 0.0) { tBall = tb; } }
  }
  // the fuel geometry in front of the ground and the ball, if any at this pixel
  var tFuel = 1e30;
  let px = vec2i(in.pos.xy);
  let fd = textureLoad(fuelDepth, px, 0);
  if (fd != V.scatter.w) {
    let fw = V.invViewProj * vec4f(in.ndc, fd, 1.0);
    tFuel = distance(fw.xyz / fw.w - V.origin.xyz, ro);
  }
  // matte (flipbook export): the volume alone, nothing behind it; embedded (2): the volume alone,
  // cut where the host's scene (its depth, bound as fuelDepth) is in front
  if (V.scatter.z > 0.5) { tGround = 1e30; tBall = 1e30; if (V.scatter.z < 1.5) { tFuel = 1e30; } }
  let tExit = min(min(min(min(min(tmax.x, tmax.y), tmax.z), tGround), tBall), tFuel);

  var radiance = vec3f(0.0);
  var trans = 1.0;
  var heat = 0.0;
  let sunDir = normalize(V.sunDir.xyz);
  let ambient = (V.skyZenith.rgb + V.skyHorizon.rgb) * 0.8;
  if (tExit > tEnter) {
    let ds = V.boxSize.w * V.skyHorizon.w;
    let jitter = fract(ign(in.pos.xy) + V.sunColor.w * 0.618034);
    var t = tEnter + ds * jitter;
    let Ta = V.smoke.w;
    for (var i = 0; i < 640; i = i + 1) {
      if (t >= tExit || trans < 0.004) { break; }
      let p = ro + rd * t;
      let uvw = p / V.boxSize.xyz;
      let s = textureSampleLevel(vol, samp, uvw, 0.0);
      let T = s.x;
      let smoke = max(s.z, 0.0);
      // smoke thins out over the last few cells before the open sides and top, so the box
      // never shows as a hard-edged cube of smoke
      let wall = min(min(min(uvw.x, 1.0 - uvw.x), min(uvw.z, 1.0 - uvw.z)) * V.boxSize.x, (1.0 - uvw.y) * V.boxSize.y);
      let fade = smoothstep(0.0, 6.0 * V.boxSize.w, wall) * nestWeight(p);
      let sigmaSmoke = smoke * V.smoke.x * fade * select(1.0, smokeDetail(p, t), smoke > 1e-4);
      let sigmaMist = mistAt(s.y, T) * V.res.w * fade;
      let sigma = sigmaSmoke + sigmaMist;
      // soot is dark, condensed water nearly white (dust a pale tan): the mix scatters by their shares
      let albedo = (sigmaSmoke * V.smoke.y + sigmaMist * select(0.92, 0.45, V.groundMap.w < 0.0)) / max(sigma, 1e-6);
      // the flame needs the smooth filter; smoke and cold air don't
      var e = vec3f(0.0);
      if (T > Ta + 300.0 || s.w > 0.01) {
        var sc = sampleTricubic(uvw);
        sc.x = flameDetail(p, sc.x, t);
        e = emission(sc) * fade;
      }
      var scat = vec3f(0.0);
      if (sigma > 1e-4) {
        // multiple scattering (Wrenninge 2015): octave k sees the optical depth attenuated by
        // 2^-k, a phase function 2^-k as forward, and 2^-k (x albedo) of the energy -- light
        // that has scattered a few times, reaching deep into a plume. Octave 0 is single
        // scattering. Soot (dark) gains little; steam and mist (white) glow through.
        let lt = textureSampleLevel(lightTex, samp, uvw, 0.0);
        let msW = 0.5 * V.scatter.x * min(albedo * 1.7, 1.0);
        var sunL = 0.0;
        var skyL = 0.0;
        var w = 1.0;
        var ext = 1.0;
        var g = 0.35;
        for (var k = 0; k < 4; k = k + 1) {
          sunL = sunL + w * exp(-ext * lt.g) * hgPhase(dot(rd, sunDir), g);
          skyL = skyL + w * exp(-ext * lt.b * V.scatter.y);
          w = w * msW;
          ext = ext * 0.5;
          g = g * 0.5;
          if (msW <= 0.0) { break; }
        }
        scat = albedo * (V.sunColor.rgb * V.sunDir.w * sunL * 6.0 + V.smoke.z * 0.0796 * fluenceAt(p) + ambient * min(skyL, 1.6));
      }
      let stepT = exp(-sigma * ds);
      // emission integrates with the step length; in-scattering with the step's opacity
      radiance = radiance + trans * (e * ds + scat * (1.0 - stepT));
      heat = heat + trans * clamp((T - Ta) / 600.0, 0.0, 1.0) * ds;
      trans = trans * stepT;
      t = t + ds;
    }
  }

  // behind the volume: the ball, the ground or the sky, seen through heat haze
  var behind = vec3f(0.0);
  if (trans > 0.004 && tFuel < 1e29 && tFuel <= tBall && tFuel <= tGround) {
    behind = textureLoad(fuelColor, px, 0).rgb;
  } else if (trans > 0.004 && tBall < 1e29 && tBall < tGround) {
    let p = ro + rd * tBall;
    let n = normalize(p - (V.obstacle.xyz - V.origin.xyz));
    let uvw = clamp(p / V.boxSize.xyz, vec3f(0.0), vec3f(1.0));
    let sh = textureSampleLevel(lightTex, samp, uvw, 0.0).r;
    // light from the fire: the glow volume a little outside the surface, facing it or not
    // fluence near the surface, half of it arriving from the hemisphere the normal faces
    let fire = fluenceAt(p + n * 0.3 * V.obstacle.w) * V.smoke.z * 0.5;
    let albedo = vec3f(0.11, 0.1, 0.095) * (0.8 + 0.4 * vnoise(n * 6.0));
    let sunL = V.sunColor.rgb * V.sunDir.w * max(dot(n, normalize(V.sunDir.xyz)), 0.0) * sh;
    // a hot rim where the flame licks it
    let Tsurf = textureSampleLevel(vol, samp, clamp((p + n * 0.6 * V.boxSize.w) / V.boxSize.xyz, vec3f(0.0), vec3f(1.0)), 0.0).x;
    let ember = blackbody(max(Tsurf, 600.0)) * smoothstep(V.smoke.w + 500.0, V.smoke.w + 1200.0, Tsurf) * 0.05 * V.emit.x;
    behind = albedo * (fire * 0.31831 + sunL + ambient * (0.6 + 0.4 * n.y)) + ember;
  } else if (trans > 0.004) {
    var rdb = rd;
    if (heat > 0.0 && V.groundColor.w > 0.0) {
      let tt = V.eye.w;
      let np = vec3f(in.pos.xy * 0.02, tt * 2.0);
      let off = vec2f(vnoise(np + vec3f(0.0, -tt * 3.0, 0.0)), vnoise(np + vec3f(17.0, -tt * 3.0, 0.0))) - 0.5;
      rdb = normalize(rd + vec3f(off.x, off.y, 0.0) * heat * 0.03 * V.groundColor.w);
    }
    var tg = 1e30;
    if (V.skyZenith.w > 0.5 && rdb.y < 0.0) { tg = -ro.y / rdb.y; }
    if (tg < 1e29) {
      let p = ro + rdb * tg;
      let fog = exp(-tg * 0.02);
      behind = mix(sky(vec3f(rdb.x, 0.0, rdb.z)), groundShade(p, tg), fog);
    } else {
      behind = sky(rdb);
    }
  }
  if (V.scatter.z > 0.5) { return vec4f(radiance, 1.0 - trans); }
  return vec4f(radiance + trans * behind, 1.0);
}`;
}

export class FireRenderer {
  private readonly vol: GPUTexture;
  private readonly fluence: GPUTexture;
  private readonly fluenceView: GPUTextureView;
  private readonly bedTex: GPUTexture;
  private readonly coreTex: GPUTexture;
  readonly fuel: FuelRenderer;
  /** The scene's fuel beds, for the ground beyond the window (world-ground.ts). */
  private readonly beds: GPUBuffer;
  private marchFuelView: GPUTextureView | null = null;
  private readonly groundLight: GPUTexture;
  private readonly clusters: GPUBuffer;
  private readonly counter: GPUBuffer;
  private readonly summary: GPUBuffer;
  /** Mappable copies of the summary, in flight (a frame or two behind). */
  private readonly summaryReads: { buffer: GPUBuffer; busy: boolean }[] = [];
  /** The fire's light as one source, read back from the GPU a frame or two late (null until the
   * first arrives); with `readLight` on, every frame's encodeInto/encode asks for one. */
  fireLight: FireLight | null = null;
  /** Read the fire's light back (for a host's light sources). */
  readLight = false;
  private readonly lightSoftening: number;
  private readonly maxClusters: number;
  private readonly light: GPUTexture;
  private readonly sampler: GPUSampler;
  private readonly view: GPUBuffer;
  private readonly lutInfo: GPUBuffer;
  private readonly lut: GPUBuffer;
  private readonly lowG: [number, number, number];
  private readonly lowL: [number, number, number];
  private readonly compute: { label: string; pipeline: GPUComputePipeline; group: GPUBindGroup; grid: [number, number, number] }[] = [];
  private readonly march: GPURenderPipeline;
  private readonly marchEmbedded: GPURenderPipeline;
  private marchGroup: GPUBindGroup | null = null;
  /** Render the volume alone with alpha = opacity (flipbook export; see flipbook.ts). */
  matte = false;
  private readonly viewData: Float32Array<ArrayBuffer> = new Float32Array(16 + 4 * 17);
  /** Nesting (physics fire/nest.ts): the child window's box in the world (m) and the rim it fades in over
   * -- a parent leaves the child's share to the child's renderer ("parent"), the child draws it ("child"). */
  nest: { lo: readonly number[]; hi: readonly number[]; feather: number; role: "parent" | "child" } | null = null;
  private lutKey = "";
  private frame = 0;
  readonly look: Look = structuredClone(DEFAULT_LOOK);
  private readonly solver: FireSolver;
  private readonly sparksDraw: SparksDraw;
  private readonly sprayDraw: SprayDraw;
  private readonly sparkDraw: GPUBuffer;
  private readonly waterDraw: GPUBuffer;

  /** `prev`: the renderer of the window this one replaces (FireWorld attachments): its look carries over. */
  constructor(
    private readonly device: GPUDevice,
    readonly sim: FireSim,
    prev: FireRenderer | null = null,
  ) {
    const solver = (this.solver = sim.solver);
    if (prev) Object.assign(this.look, structuredClone(prev.look));
    const g = solver.grid;
    const [nx, ny, nz] = g.dims;
    const tex = (size: [number, number, number], label: string) =>
      device.createTexture({ size, dimension: "3d", format: "rgba16float", usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING, label });
    this.lowG = [Math.ceil(nx / GLOW_DOWN), Math.ceil(ny / GLOW_DOWN), Math.ceil(nz / GLOW_DOWN)];
    this.lowL = [Math.ceil(nx / LIGHT_DOWN), Math.ceil(ny / LIGHT_DOWN), Math.ceil(nz / LIGHT_DOWN)];
    this.vol = tex([nx, ny, nz], "fire vol");
    this.fluence = tex(this.lowG, "fire fluence");
    this.fluenceView = this.fluence.createView();
    this.groundLight = device.createTexture({ size: [GROUND_MAP, GROUND_MAP], format: "rgba16float", usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING, label: "fire ground light" });
    const block = Math.ceil(nx / CLUSTERS_ACROSS);
    const cl: [number, number, number] = [Math.ceil(nx / block), Math.ceil(ny / block), Math.ceil(nz / block)];
    const maxClusters = cl[0] * cl[1] * cl[2];
    this.maxClusters = maxClusters;
    this.lightSoftening = 0.6 * block * g.dx;
    this.clusters = device.createBuffer({ size: maxClusters * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, label: "fire clusters" });
    this.counter = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, label: "fire cluster count" });
    this.light = tex(this.lowL, "fire light");
    this.sampler = device.createSampler({ magFilter: "linear", minFilter: "linear", addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge", addressModeW: "clamp-to-edge" });
    this.view = device.createBuffer({ size: this.viewData.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: "fire view" });
    this.lutInfo = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.lut = device.createBuffer({ size: 256 * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });

    const addCompute = (code: string, label: string, res: GPUBindingResource[], grid: [number, number, number], wg: [number, number, number] = [WG3, WG3, WG3]) => {
      const pipeline = computePipeline(device, code, label);
      const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: res.map((resource, binding) => ({ binding, resource })) });
      this.compute.push({ label, pipeline, group, grid: grid.map((n, i) => Math.ceil(n / wg[i]!)) as [number, number, number] });
    };
    const v = (t: GPUTexture) => t.createView();
    this.bedTex = device.createTexture({ size: [nx, nz], format: "rgba16float", usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING, label: "fire bed" });
    addCompute(groundPackSource(nx, nz), "fire bed pack", [{ buffer: solver.buffers.ground }, v(this.bedTex)], [nx, nz, 1], [8, 8, 1]);
    this.coreTex = device.createTexture({ size: [nx, nz], format: "rgba16float", usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING, label: "fire bed core" });
    addCompute(groundPackSource(nx, nz), "fire core pack", [{ buffer: solver.buffers.core }, v(this.coreTex)], [nx, nz, 1], [8, 8, 1]);
    addCompute(packSource(g), "fire pack", [{ buffer: solver.buffers.q }, v(this.vol), { buffer: solver.buffers.reaction }, { buffer: solver.buffers.flags }], [nx, ny, nz]);
    const clusterBufs = [{ buffer: this.view }, { buffer: this.clusters }, { buffer: this.counter }];
    addCompute(clusterSource(g, block, cl), "fire clusters", [{ buffer: this.view }, { buffer: this.lutInfo }, { buffer: this.lut }, v(this.vol), { buffer: this.clusters }, { buffer: this.counter }], cl, [1, 1, 1]);
    this.summary = device.createBuffer({ size: 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, label: "fire light summary" });
    addCompute(lightSummarySource(maxClusters), "fire light summary", [{ buffer: this.clusters }, { buffer: this.counter }, { buffer: this.summary }], [64, 1, 1], [64, 1, 1]);
    addCompute(irradianceSource(this.lowG, maxClusters), "fire fluence", [...clusterBufs, v(this.fluence)], this.lowG);
    addCompute(groundLightSource(GROUND_MAP, maxClusters), "fire ground light", [...clusterBufs, v(this.groundLight)], [GROUND_MAP, GROUND_MAP, 1], [8, 8, 1]);
    addCompute(lightSource(this.lowL), "fire light", [{ buffer: this.view }, v(this.vol), this.sampler, v(this.light)], this.lowL);
    this.beds = device.createBuffer({ size: (4 + MAX_BEDS * 8) * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: "fire beds" });

    this.sparksDraw = new SparksDraw(device, sim.sparks);
    this.sprayDraw = new SprayDraw(device, sim.spray);
    this.waterDraw = device.createBuffer({ size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: "water draw" });
    this.sparkDraw = device.createBuffer({ size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: "sparks draw" });
    const marchCode = marchSource();
    // (embedded, the pass carries the host's resolved depth read-only, for the sparks and spray to
    // be tested against: the march ignores it as an attachment -- it reads it as a texture)
    const march = (embedded: boolean) => renderPipeline(device, `${marchCode}|${embedded}`, () => {
      const module = device.createShaderModule({ code: marchCode, label: "fire march" });
      return device.createRenderPipeline({
        label: "fire march",
        layout: "auto",
        vertex: { module, entryPoint: "vs" },
        fragment: { module, entryPoint: "fs", targets: [{ format: "rgba16float" }] },
        ...(embedded ? { depthStencil: { format: "depth32float" as const, depthWriteEnabled: false, depthCompare: "always" as const } } : {}),
        primitive: { topology: "triangle-list" },
      });
    });
    this.march = march(false);
    this.marchEmbedded = march(true);
    this.fuel = new FuelRenderer(
      device,
      sim,
      { view: this.view, lutInfo: this.lutInfo, lut: this.lut, bed: this.bedTex.createView(), core: this.coreTex.createView(), fluence: this.fluenceView, light: this.light.createView(), sampler: this.sampler, beds: this.beds },
      VIEW_WGSL,
      LUT_WGSL,
    );
  }

  /** The march's bind group (rebuilt when the fuel targets are resized). */
  private marchBindings(): GPUBindGroup {
    if (this.marchGroup && this.marchFuelView === this.fuel.colorView) return this.marchGroup;
    this.marchFuelView = this.fuel.colorView;
    this.marchGroup = this.marchGroupWith(this.fuel.colorView, this.fuel.depthView);
    return this.marchGroup;
  }

  /** The march's bindings, with the depth it is cut by (its own fuel geometry's, or a host's). */
  private marchGroupWith(color: GPUTextureView, depth: GPUTextureView, pipeline = this.march): GPUBindGroup {
    const v = (t: GPUTexture) => t.createView();
    return this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [{ buffer: this.view }, { buffer: this.lutInfo }, { buffer: this.lut }, v(this.vol), this.fluenceView, v(this.light), this.sampler, v(this.groundLight), v(this.bedTex), v(this.coreTex), color, depth, { buffer: this.beds }, { buffer: this.sim.surface.buffer }].map((resource, binding) => ({ binding, resource })),
    });
  }

  /** Shader compile messages for every render pipeline (for a status line). */
  static async checkShaders(device: GPUDevice, grid: Grid): Promise<string[]> {
    const low: [number, number, number] = [8, 8, 8];
    const out: string[] = [];
    for (const [label, code] of [["pack", packSource(grid)], ["clusters", clusterSource(grid, 8, low)], ["fluence", irradianceSource(low, 512)], ["ground", groundLightSource(GROUND_MAP, 512)], ["light", lightSource(low)], ["march", marchSource()]] as const) {
      const info = await device.createShaderModule({ code, label }).getCompilationInfo();
      for (const m of info.messages) if (m.type === "error") out.push(`${label}:${m.lineNum}:${m.linePos} ${m.message}`);
    }
    for (const [label, code] of FuelRenderer.sources(VIEW_WGSL, LUT_WGSL, gridWgsl(grid))) {
      const info = await device.createShaderModule({ code, label }).getCompilationInfo();
      for (const m of info.messages) if (m.type === "error") out.push(`${label}:${m.lineNum}:${m.linePos} ${m.message}`);
    }
    return out;
  }

  private updateLut(): void {
    const key = `${this.look.whitePoint}`;
    if (key === this.lutKey) return;
    this.lutKey = key;
    const { data, minKelvin, maxKelvin, size } = blackbodyLut({ whitePoint: this.look.whitePoint, size: 256 });
    this.device.queue.writeBuffer(this.lut, 0, data);
    this.device.queue.writeBuffer(this.lutInfo, 0, new Float32Array([minKelvin, maxKelvin, this.look.gamma, size]));
  }

  /** Encodes the volume passes and the march into `target` (rgba16float, e.g. HdrPost.hdrView):
   * the fire with its own sky, ground and fuel geometry (the app; flipbooks with `matte`). */
  encode(encoder: GPUCommandEncoder, target: GPUTextureView, width: number, height: number, viewProj: Mat4, eye: readonly number[], time: number, profiler?: TimestampProfiler): void {
    // (standalone: the render frame is the world's; boxes stay near its origin)
    const vp = this.prepare(encoder, width, height, viewProj, [0, 0, 0], eye, [0, 0, 0], time, this.matte ? 1 : 0, 1, profiler);
    this.fuel.encode(encoder, width, height, viewProj, time, profiler);
    const rp = encoder.beginRenderPass({ colorAttachments: [{ view: target, loadOp: "clear", storeOp: "store", clearValue: [0, 0, 0, 1] }], timestampWrites: profiler?.timestampWrites("r:march+particles") });
    rp.setPipeline(this.march);
    rp.setBindGroup(0, this.marchBindings());
    rp.draw(3);
    this.drawParticles(rp, vp, height);
    rp.end();
  }

  /** The packed volume is written by someone else (a render cache replay, cinema/render-cache.ts):
   * the per-frame passes leave it alone instead of packing the solver's fields into it. */
  externalVolume = false;

  /** Packs the solver's fields into the volume now (the pack pass alone): for a render cache capture. */
  encodePack(encoder: GPUCommandEncoder): void {
    const c = this.compute.find((x) => x.label === "fire pack")!;
    const pass = encoder.beginComputePass({ label: "fire pack" });
    pass.setPipeline(c.pipeline);
    pass.setBindGroup(0, c.group);
    pass.dispatchWorkgroups(...c.grid);
    pass.end();
  }

  /** For the path tracer (pathtrace/fire.ts): the view uniforms, the packed volume and the fire's
   * light clusters (2 vec4 each: window position m, then intensity W/sr), current after
   * preparePathTrace. */
  pathTraceInputs(): { view: GPUBuffer; lutInfo: GPUBuffer; lut: GPUBuffer; vol: GPUTexture; sampler: GPUSampler; clusters: GPUBuffer; counter: GPUBuffer; maxClusters: number } {
    return { view: this.view, lutInfo: this.lutInfo, lut: this.lut, vol: this.vol, sampler: this.sampler, clusters: this.clusters, counter: this.counter, maxClusters: this.maxClusters };
  }

  /** The per-frame passes alone (view uniforms, the packed volume, the light clusters), without the
   * march: what the path tracer reads. */
  preparePathTrace(encoder: GPUCommandEncoder, width: number, height: number, viewProj: Mat4, eye: readonly number[], time: number): void {
    this.prepare(encoder, width, height, viewProj, [0, 0, 0], eye, [0, 0, 0], time, 0, 1);
  }

  /** Renders into a host's frame (host.ts): the volume, sparks and spray at `scale` of the host's
   * resolution, cut by the host's depth, blended over its colour. No sky, ground or fuel geometry:
   * those are the host's. */
  encodeInto(encoder: GPUCommandEncoder, host: HostFrame, compositor: HostCompositor, scale = 0.5, profiler?: TimestampProfiler): void {
    const w = Math.max(16, Math.round(host.width * scale)), h = Math.max(16, Math.round(host.height * scale));
    // (the render frame is the window's own: the GPU sees only window-local positions, whatever
    // the world's scale -- a host's world may be a thousand kilometres across)
    const vp = this.prepare(encoder, w, h, host.viewProj, host.anchor ?? [0, 0, 0], host.eye, this.solver.origin, host.time, 2, host.reversedZ ? 0 : 1, profiler);
    // the fuel's wood (logs, objects) as geometry in the host's frame first, so the march is
    // cut by it like by anything else of the host's
    if (this.hostGeometry && host.depthFormat) this.fuel.encodeInto(encoder, host, vp, this.solver.origin, host.time, this.hostGrass);
    const depth = compositor.resolveDepth(encoder, host, w, h);
    if (!this.embedTex || this.embedTex.width !== w || this.embedTex.height !== h) {
      this.embedTex?.destroy();
      this.embedTex = this.device.createTexture({ size: [w, h], format: "rgba16float", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING, label: "fire embedded" });
    }
    if (!this.embedGroup || this.embedDepth !== depth) {
      this.embedDepth = depth;
      this.embedBlank ??= this.device.createTexture({ size: [1, 1], format: "rgba16float", usage: GPUTextureUsage.TEXTURE_BINDING, label: "fire no fuel colour" });
      this.embedGroup = this.marchGroupWith(this.embedBlank.createView(), depth, this.marchEmbedded);
    }
    const rp = encoder.beginRenderPass({
      colorAttachments: [{ view: this.embedTex.createView(), loadOp: "clear", storeOp: "store", clearValue: [0, 0, 0, 0] }],
      depthStencilAttachment: { view: depth, depthReadOnly: true },
      timestampWrites: profiler?.timestampWrites("r:march+particles"),
    });
    rp.setPipeline(this.marchEmbedded);
    rp.setBindGroup(0, this.embedGroup);
    rp.draw(3);
    // sparks and spray hidden by the host's scene (behind a blade where the resolve kept the near
    // depth, seen where it kept the far: the composite's depth-matched upsample sorts that out)
    this.drawParticles(rp, vp, h, host.reversedZ ? "greater" : "less");
    rp.end();
    compositor.composite(encoder, this.embedTex, host);
  }
  /** The smoke's shadow on the ground under the window, for a host's own lighting: writes the sun's
   * transmittance into `target` (a square rgba8unorm STORAGE_BINDING texture, r = transmittance)
   * over the window's footprint, `groundShadowFrame()` (world metres). Call after encodeInto in the
   * same frame (it reads the light volume that prepared). */
  encodeGroundShadow(encoder: GPUCommandEncoder, target: GPUTextureView, size: number): void {
    const [nx, , nz] = this.solver.grid.dims;
    const code = groundShadowSource(size, nx, nz);
    const pipeline = computePipeline(this.device, code, "fire ground shadow");
    if (!this.shadowGroup || this.shadowGroup.view !== target || this.shadowGroup.pipeline !== pipeline) {
      this.shadowGroup = {
        view: target, pipeline,
        group: this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ buffer: this.view }, this.light.createView(), this.sampler, { buffer: this.solver.buffers.floor }, target].map((resource, binding) => ({ binding, resource })) }),
      };
    }
    const pass = encoder.beginComputePass({ label: "fire ground shadow" });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, this.shadowGroup.group);
    pass.dispatchWorkgroups(Math.ceil(size / 8), Math.ceil(size / 8));
    pass.end();
  }
  /** The ground shadow's footprint: the window's corner (x, z) and size (x, z), world metres. */
  groundShadowFrame(): { origin: [number, number]; size: [number, number] } {
    const o = this.solver.origin, s = this.solver.grid.size;
    return { origin: [o[0], o[2]], size: [s[0], s[2]] };
  }
  private shadowGroup: { view: GPUTextureView; pipeline: GPUComputePipeline; group: GPUBindGroup } | null = null;
  /** Embedded: draw the fuel's wood into the host's frame (needs HostFrame.depthFormat). */
  hostGeometry = true;
  /** Embedded: also draw the fuel's own grass blades (when the host has no grass of its own there). */
  hostGrass = false;
  private embedTex: GPUTexture | null = null;
  private embedGroup: GPUBindGroup | null = null;
  private embedDepth: GPUTextureView | null = null;
  private embedBlank: GPUTexture | null = null;

  /** View uniforms and the per-frame compute passes; returns the render frame's view-projection.
   * `viewProj` maps (world - `anchor`) to clip; the shaders work in a frame whose origin is `frame`
   * (world metres, double precision here). `mode`: 0 the whole scene, 1 matte, 2 embedded. */
  private prepare(encoder: GPUCommandEncoder, width: number, height: number, viewProj: ArrayLike<number>, anchor: readonly number[], eye: readonly number[], frame: readonly number[], time: number, mode: number, farDepth: number, profiler?: TimestampProfiler): Float32Array {
    const L = this.look, g = this.solver.grid, sky = L.skyColors ?? SKIES[L.sky];
    this.updateLut();
    this.device.queue.writeBuffer(this.lutInfo, 8, new Float32Array([L.gamma]));
    const vp = translated(viewProj, [frame[0]! - anchor[0]!, frame[1]! - anchor[1]!, frame[2]! - anchor[2]!]);
    const d = this.viewData;
    d.set(inverted(vp) ?? vp, 0);
    const s = Math.hypot(...L.sunDirection) || 1;
    d.set([eye[0]! - frame[0]!, eye[1]! - frame[1]!, eye[2]! - frame[2]!, time], 16);
    d.set([...g.size, g.dx], 20);
    d.set([L.sunDirection[0] / s, L.sunDirection[1] / s, L.sunDirection[2] / s, L.sunIntensity], 24);
    d.set([...sky.sun, this.frame++ % 4096], 28);
    d.set([...sky.zenith, L.ground && mode === 0 ? 1 : 0], 32);
    d.set([...sky.horizon, L.step], 36);
    d.set([...sky.ground, L.haze], 40);
    d.set([L.intensity, L.flameBase, L.sootEmission, L.blueCore], 44);
    d.set([L.smokeDensity, L.smokeAlbedo, L.glow, this.solver.params.ambient], 48);
    d.set([width, height, this.lightSoftening, L.mist], 52);
    const o = this.solver.obstacle;
    d.set(o && mode !== 2 ? [o.center[0] - frame[0]!, o.center[1] - frame[1]!, o.center[2] - frame[2]!, o.radius] : [0, 0, 0, 0], 56);
    d.set([g.size[0] / 2, g.size[2] / 2, 4 * Math.max(g.size[0], g.size[2]), L.vapour === "dust" ? -1 : L.humidity], 60);
    d.set([L.multiScatter, L.skyOcclusion, mode, farDepth], 64);
    const og = this.solver.origin;
    d.set([og[0] - frame[0]!, og[1] - frame[1]!, og[2] - frame[2]!, 0], 68);
    const nb = this.nest;
    // (window coordinates: the march's p is relative to this window's corner)
    d.set(nb ? [nb.lo[0]! - og[0], nb.lo[1]! - og[1], nb.lo[2]! - og[2], nb.role === "parent" ? 1 : 2] : [0, 0, 0, 0], 72);
    d.set(nb ? [nb.hi[0]! - og[0], nb.hi[1]! - og[1], nb.hi[2]! - og[2], nb.feather] : [0, 0, 0, 0], 76);
    // (the corner wrapped in doubles: noise in f32 world coordinates ~1000 km out steps by centimetres)
    const wrap = (v: number) => v - Math.floor(v / 4096) * 4096;
    d.set([wrap(og[0]), wrap(og[1]), wrap(og[2]), L.detail ?? 0], 80);
    this.device.queue.writeBuffer(this.view, 0, d);
    this.device.queue.writeBuffer(this.beds, 0, packBeds(this.solver.beds, this.solver.deposits as never));

    this.device.queue.writeBuffer(this.counter, 0, new Uint32Array(4));
    // (with a profiler, every pass on its own and timed: scripts/profile.ts)
    const pass = profiler ? null : encoder.beginComputePass({ label: "fire render prep" });
    for (const c of this.compute) {
      if (this.externalVolume && c.label === "fire pack") continue;
      const p = pass ?? profiler!.beginPass(encoder, `r:${c.label}`);
      p.setPipeline(c.pipeline);
      p.setBindGroup(0, c.group);
      p.dispatchWorkgroups(...c.grid);
      if (!pass) p.end();
    }
    pass?.end();
    if (this.readLight) this.copyLight(encoder);
    return new Float32Array(vp);
  }

  private pendingLight: { buffer: GPUBuffer; busy: boolean } | null = null;
  private copyLight(encoder: GPUCommandEncoder): void {
    let r = this.summaryReads.find((x) => !x.busy);
    if (!r) {
      if (this.summaryReads.length >= 3) return;
      r = { buffer: this.device.createBuffer({ size: 32, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, label: "fire light read" }), busy: false };
      this.summaryReads.push(r);
    }
    encoder.copyBufferToBuffer(this.summary, 0, r.buffer, 0, 32);
    r.busy = true;
    this.pendingLight = r;
  }

  /** After the frame's submit: maps the summary copied this frame (FireRenderer.fireLight). */
  afterSubmit(): void {
    const r = this.pendingLight;
    if (!r) return;
    this.pendingLight = null;
    const origin = [...this.solver.origin];
    r.buffer.mapAsync(GPUMapMode.READ).then(() => {
      const d = new Float32Array(r.buffer.getMappedRange().slice(0));
      r.buffer.unmap();
      r.busy = false;
      this.fireLight = d[7]! > 0
        ? { position: [origin[0]! + d[0]!, origin[1]! + d[1]!, origin[2]! + d[2]!], intensity: [d[4]!, d[5]!, d[6]!], radius: d[3]! }
        : { position: [origin[0]!, origin[1]!, origin[2]!], intensity: [0, 0, 0], radius: 0 };
    }, () => { r.busy = false; });
  }

  private drawParticles(rp: GPURenderPassEncoder, viewProj: Float32Array, height: number, compare: GPUCompareFunction | null = null): void {
    const g = this.solver.grid, sp = this.sim.sparks.settings, ws = this.sim.spray.settings;
    const scale = Math.max(0.5, height / 720);
    // (at least a pixel or so wide: thinner streaks rasterise as dashes, the more so at a host's half resolution)
    this.device.queue.writeBuffer(this.sparkDraw, 0, new Float32Array([...viewProj, Math.max(1.2, sp.size * scale), sp.brightness, g.dx, sp.streak / 60]));
    this.sparksDraw.encodeDraw(rp, { view: this.view, lutInfo: this.lutInfo, lut: this.lut, draw: this.sparkDraw }, compare);
    this.device.queue.writeBuffer(this.waterDraw, 0, new Float32Array([...viewProj, Math.max(1.4, ws.size * scale), ws.opacity, 0, 0.6 / 60]));
    this.sprayDraw.encodeDraw(rp, { view: this.view, draw: this.waterDraw, fluence: this.fluenceView, sampler: this.sampler }, compare);
  }

  destroy(): void {
    for (const t of [this.vol, this.fluence, this.groundLight, this.light, this.bedTex, this.coreTex]) t.destroy();
    this.embedTex?.destroy();
    this.embedBlank?.destroy();
    this.fuel.destroy();
    for (const b of [this.view, this.lutInfo, this.lut, this.clusters, this.counter, this.summary, this.sparkDraw, this.waterDraw]) b.destroy();
    for (const r of this.summaryReads) r.buffer.destroy();
  }
}

export { multiply };
