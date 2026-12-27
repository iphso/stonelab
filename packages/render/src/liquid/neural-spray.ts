import type { TimestampProfiler } from "webgpu-compute-kit";
import { PHYSICAL_SKY_WGSL } from "./sky.js";
import { VIEW } from "./render-shaders.js";
import { SPRAY_WEIGHTS, type SprayWeights } from "./neural-spray-weights.js";
import { AIR_SCALE } from "@stonelab/physics/liquid/whitewater";

/**
 * Neural spray: the white water in the air drawn by a small learned model instead of discs, trained (in
 * ../vtxshade/spray) on path-traced renders of each spray particle as a cloud of water droplets, under Tide's own
 * sky and sun. Deferred, so the network runs once per particle and once per covered pixel:
 *
 *   1. feature pass (half resolution, additive): each particle's vertex shader runs the particle network P (its age,
 *      speed, and motion against the view and the sun) to a cross-section and C features, and draws a Gaussian
 *      footprint, smeared along its path over the shutter, into two rgba16float targets: optical depth tau and
 *      tau-weighted features. Depth-tested against the liquid surface the raymarch wrote.
 *   2. decode pass (full resolution, premultiplied over the image): the decoder D turns the mean features, tau, the
 *      pixel's size, the view and sun directions and a per-pixel random number (droplet glints) into an opacity and
 *      weights on the sun and on Tide's sky (skyDome at four probe directions), then tone-maps like the raymarch.
 *
 * Order independent, like the sprites. The weights (neural-spray-weights.ts) come from vtxshade/spray/export_tide.py.
 */

/** float32 -> IEEE half bits (round to nearest; below half's normal range flushes to zero, above it saturates). */
function toHalf(v: number): number {
  const x = new Uint32Array(new Float32Array([v]).buffer)[0]!;
  const sign = (x >>> 16) & 0x8000;
  const e = ((x >>> 23) & 0xff) - 127 + 15;
  if (e <= 0) return sign;
  if (e >= 31) return sign | 0x7bff;
  return sign | ((e << 10) + (((x & 0x7fffff) + 0x1000) >>> 13));
}

/** Unrolled WGSL for a ReLU MLP: `fn name(x: array<f32, nin>) -> array<f32, nout>`. */
function mlpWgsl(name: string, layers: SprayWeights["P"]): string {
  const f = (v: number) => {
    const s = v.toPrecision(7);
    return s.includes(".") || s.includes("e") ? s : `${s}.0`;
  };
  const nin = layers[0]!.w[0]!.length;
  const nout = layers[layers.length - 1]!.b.length;
  const lines: string[] = [`fn ${name}(x0: array<f32, ${nin}>) -> array<f32, ${nout}> {`];
  layers.forEach((layer, li) => {
    const last = li === layers.length - 1;
    const n = layer.b.length;
    lines.push(`  var x${li + 1}: array<f32, ${n}>;`);
    layer.w.forEach((row, o) => {
      const sum = row.map((w, i) => `${f(w)} * x${li}[${i}]`).join(" + ");
      lines.push(`  x${li + 1}[${o}] = ${last ? "" : "max(0.0, "}${f(layer.b[o]!)} + ${sum}${last ? "" : ")"};`);
    });
  });
  lines.push(`  return x${layers.length};`, "}");
  return lines.join("\n");
}

function constants(w: SprayWeights): string {
  return /* wgsl */ `
const NS_RAD_CELLS: f32 = ${w.rad_cells};
const NS_ELONG_CELLS: f32 = ${w.elong_cells};
const NS_TAU_SCALE: f32 = ${w.tau_scale};
const NS_SR_REF: f32 = ${w.sr_ref};
const NS_MIN_PX: f32 = ${w.min_px};
const NS_SHUTTER: f32 = ${w.shutter};
// How far out a footprint is drawn, in sigmas (the rest of the Gaussian is ~0.2% of it).
const NS_EXTENT: f32 = 3.0;
const NS_GLINT_PX: f32 = 0.8;
const NS_GLINT_OCC: f32 = 0.5;
`;
}

function featureSource(w: SprayWeights): string {
  return /* wgsl */ `
${VIEW.wgsl("View")}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<storage, read> positions: array<vec4f>;
@group(0) @binding(2) var<storage, read> velocities: array<vec4f>;
@group(0) @binding(3) var<storage, read> sprayList: array<u32>;
@group(0) @binding(4) var field: texture_3d<f32>;
@group(0) @binding(5) var fieldSampler: sampler;
@group(0) @binding(6) var depth: texture_depth_2d;
@group(0) @binding(7) var<uniform> params: SprayParams;
${PARAMS_WGSL}
${constants(w)}
${mlpWgsl("particleNet", w.P)}

fn softplus(x: f32) -> f32 { return select(log(1.0 + exp(x)), x, x > 15.0); }

struct FeatOut {
  @builtin(position) pos: vec4f,
  // Position in the footprint, in sigmas (along the path, across it).
  @location(0) uv: vec2f,
  // tau per unit of the normalised kernel's exp() term, and the particle's features.
  @location(1) @interpolate(flat) amp: f32,
  @location(2) @interpolate(flat) f0: vec4f,
  @location(3) @interpolate(flat) f1: vec3f,
  @location(4) @interpolate(flat) ndcZ: f32,
  // Glint noise carried by the particle: px from its centre, its lattice spacing (px) and its seed.
  @location(5) cell: vec2f,
  @location(6) @interpolate(flat) seed: u32,
  @location(7) @interpolate(flat) spacing: f32,
};

@vertex
fn vertexMain(@builtin(vertex_index) v: u32, @builtin(instance_index) instance: u32) -> FeatOut {
  let i = sprayList[instance];
  var out: FeatOut;
  out.pos = vec4f(2.0, 2.0, 2.0, 1.0);
  out.uv = vec2f(0.0);
  out.amp = 0.0;
  out.f0 = vec4f(0.0);
  out.f1 = vec3f(0.0);
  out.ndcZ = 0.0;
  out.cell = vec2f(0.0);
  out.seed = i;
  out.spacing = 1.0;
  let pos4 = positions[i];
  let vel = velocities[i];
  // Drawn by its air (whitewater.ts AIR_SCALE), which eases in and out as it becomes and stops being spray.
  // (params.airFade 0: drawn while it is spray, as the sprites are)
  let air = select(select(0.0, 1.0, vel.w < 0.5), fract(vel.w) / ${AIR_SCALE.toFixed(3)}, params.airFade > 0.5);
  if (pos4.w <= 0.0 || air < 0.05) { return out; }
  let clip = view.viewProj * vec4f(pos4.xyz, 1.0);
  if (clip.w <= 1e-3) { return out; }
  // The simulation's cell size (sprayRadius is 0.22 cells; view.voxel is the render field's, not the grid's).
  let dx = view.sprayRadius / 0.22;
  // The particle network's inputs (vtxshade spray_train.py Spray.particle_in).
  let speed = length(vel.xyz);
  let vh = select(vec3f(0.0), vel.xyz / speed, speed > 1e-6);
  let toP = normalize(pos4.xyz - view.cameraPos);
  let y = particleNet(array<f32, 8>(clamp(pos4.w / 2.5, 0.0, 2.0), log(1.0 + speed), dot(vh, toP), dot(vh, view.lightDir), vh.y, log(dx / 0.0125), params.mist.x, params.mist.y));
  // Fades in as it leaves the liquid (the field's density, as the sprites do) and out over its last half second.
  let liquid = textureSampleLevel(field, fieldSampler, pos4.xyz / view.domain, 0.0).r;
  let emerged = 1.0 - smoothstep(0.15, view.iso, liquid);
  let area = softplus(y[0]) * clamp(pos4.w / 0.5, 0.0, 1.0) * emerged * smoothstep(0.0, 1.0, air) * dx * dx;
  // Footprint: sigma = the learned radius on screen (px of this target), at least NS_MIN_PX; smeared along the
  // screen path over the shutter (a box of length L convolved: sigma_along^2 = sigma^2 + L^2 / 12).
  let res = view.viewport;
  let pxPerNdc = 0.5 * res;
  let fy = view.viewProj[1][1];
  let sigma = max(NS_RAD_CELLS * dx * fy * pxPerNdc.y / clip.w, NS_MIN_PX);
  let before = view.viewProj * vec4f(pos4.xyz - vel.xyz * NS_SHUTTER, 1.0);
  let now = clip.xy / clip.w * vec2f(1.0, -1.0) * pxPerNdc;
  var path = vec2f(0.0);
  if (before.w > 1e-3) { path = now - before.xy / before.w * vec2f(1.0, -1.0) * pxPerNdc; }
  let L = length(path);
  let ax = select(vec2f(1.0, 0.0), path / max(L, 1e-6), L > 1e-4);
  // The parcel's spread along its flight (a world Gaussian of NS_ELONG_CELLS), projected: along the screen path too.
  let ahead = view.viewProj * vec4f(pos4.xyz + vh * (NS_ELONG_CELLS * dx), 1.0);
  var spread = vec2f(0.0);
  if (ahead.w > 1e-3) { spread = ahead.xy / ahead.w * vec2f(1.0, -1.0) * pxPerNdc - now; }
  let sa = sqrt(sigma * sigma + L * L / 12.0 + dot(spread, spread));
  let corners = array<vec2f, 6>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0), vec2f(-1.0, 1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0));
  let c = corners[v] * NS_EXTENT;
  let mid = now - 0.5 * path;
  let offPx = ax * (c.x * sa) + vec2f(-ax.y, ax.x) * (c.y * sigma);
  let px = mid + offPx;
  out.pos = vec4f(px / pxPerNdc * vec2f(1.0, -1.0) * clip.w, clip.z, clip.w);
  out.uv = c;
  // tau = area / depth^2 (the solid angle it covers) * kernel(px) * (px per steradian) * scale;
  // kernel = exp(-|uv|^2 / 2) / (2 pi sa sigma)
  let sr = (fy * pxPerNdc.y) * (fy * pxPerNdc.y);
  out.amp = area / (clip.w * clip.w) * sr * NS_TAU_SCALE / (6.2831853 * sa * sigma);
  out.f0 = vec4f(y[1], y[2], y[3], y[4]);
  out.f1 = vec3f(y[5], y[6], y[7]);
  out.ndcZ = clip.z / clip.w;
  // The glints' coordinates: px in the footprint with its motion taken out (spray_train.py: offPx less the stretch along
  // the path), so each one smears over the shutter with the footprint.
  out.cell = (ax * c.x + vec2f(-ax.y, ax.x) * c.y) * sigma;
  out.spacing = max(0.5 * sigma, ${w.pkind === "points" ? "3.0 * NS_GLINT_PX" : "1.0"});
  return out;
}

struct Targets {
  @location(0) a: vec4f,
  @location(1) b: vec4f,
  ${w.pnoise ? "@location(2) c: f32," : ""}
};

// vtxshade spray_train.py hash_u32 / value_noise, exactly.
fn hashBits(seed: u32, x: i32, y: i32) -> u32 {
  var h = (seed * 0x8da6b343u) ^ (bitcast<u32>(x) * 0xd8163841u) ^ (bitcast<u32>(y) * 0xcb1ab31fu);
  h = (h ^ (h >> 16u)) * 0x7feb352du;
  h = (h ^ (h >> 15u)) * 0x846ca68bu;
  return h ^ (h >> 16u);
}

fn hashCell(seed: u32, x: i32, y: i32) -> f32 { return f32(hashBits(seed, x, y)) / 2147483648.0 - 1.0; }

fn valueNoise(seed: u32, q: vec2f) -> f32 {
  let i = floor(q);
  var f = q - i;
  f = f * f * (3.0 - 2.0 * f);
  let x = i32(i.x);
  let y = i32(i.y);
  return mix(mix(hashCell(seed, x, y), hashCell(seed, x + 1, y), f.x), mix(hashCell(seed, x, y + 1), hashCell(seed, x + 1, y + 1), f.x), f.y);
}

// spray_train.py glint_points: bumps of sigma NS_GLINT_PX at hashed positions, at most one per lattice cell, each of
// integral spacing^2 (so their mean is NS_GLINT_OCC at any spacing).
fn glintPoints(seed: u32, d: vec2f, s: f32) -> f32 {
  let i = floor(d / s);
  var sum = 0.0;
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      let cx = i32(i.x) + dx;
      let cy = i32(i.y) + dy;
      // One hash: 8 bits occupancy, 12 bits each for the position in the cell.
      let h = hashBits(seed, cx, cy);
      if (f32(h & 255u) / 256.0 >= NS_GLINT_OCC) { continue; }
      let p = (vec2f(f32(cx), f32(cy)) + (vec2f(f32((h >> 8u) & 4095u), f32(h >> 20u)) + 0.5) / 4096.0) * s;
      let r = d - p;
      sum += exp(-0.5 * dot(r, r) / (NS_GLINT_PX * NS_GLINT_PX));
    }
  }
  return sum * s * s / (6.2831853 * NS_GLINT_PX * NS_GLINT_PX);
}

// The particle's glints, moving with it. (Cross-fading to a fresh pattern a few times a second -- twinkling -- was
// tried: it measured no steadier and cost a second evaluation.)
fn glints(seed: u32, d: vec2f, s: f32) -> f32 {
  ${w.pkind === "points" ? "return glintPoints(seed * 2654435761u, d, s);" : "return valueNoise(seed * 2654435761u, d / s);"}
}

@fragment
fn fragmentMain(in: FeatOut) -> Targets {
  // Behind the liquid surface (the raymarch's depth, at the full resolution): hidden.
  let full = vec2f(textureDimensions(depth));
  let scale = full / view.viewport;
  let d = textureLoad(depth, vec2i(min(in.pos.xy * scale, full - 1.0)), 0);
  if (in.ndcZ >= d) { discard; }
  let tau = in.amp * exp(-0.5 * dot(in.uv, in.uv));
  return Targets(vec4f(tau, tau * in.f0.xyz), vec4f(tau * in.f0.w, tau * in.f1)${w.pnoise ? ", tau * glints(in.seed, in.cell, in.spacing)" : ""});
}
`;
}

function decodeSource(w: SprayWeights): string {
  return /* wgsl */ `
${VIEW.wgsl("View")}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var featA: texture_2d<f32>;
@group(0) @binding(2) var featB: texture_2d<f32>;
@group(0) @binding(3) var featSampler: sampler;
@group(0) @binding(4) var<uniform> params: SprayParams;
// The water droplet's phase function per channel over the scattering angle (vtxshade spray/phase.py: the glint,
// the forward glow, both rainbows and the dark band between them), per steradian.
@group(0) @binding(5) var phaseTex: texture_1d<f32>;
${w.pnoise ? "@group(0) @binding(6) var featC: texture_2d<f32>;" : ""}
${PARAMS_WGSL}
${constants(w)}
${PHYSICAL_SKY_WGSL}
${mlpWgsl("decoder", w.D)}

// Tide's skyDome without the sun's disc (render-shaders.ts; kept in step by hand).
fn skyDome(rd: vec3f) -> vec3f {
  let up = clamp(rd.y, -1.0, 1.0);
  var col = mix(view.horizon, view.zenith, pow(max(up, 0.0), 0.6));
  if (view.skyModel > 0.5 && view.skyModel < 1.5) { col = physicalSky(normalize(vec3f(rd.x, max(rd.y, 0.0), rd.z))); }
  let sun = max(dot(rd, view.lightDir), 0.0);
  col = col + view.sunColor * view.sunGlow * (pow(sun, 6.0) * 0.6 + pow(sun, 1.5) * 0.15) * exp(-max(up, 0.0) * 5.0);
  col = mix(col, view.below, smoothstep(0.0, -0.3, up));
  return col + view.sunColor * vec3f(1.0, 0.92, 0.8) * pow(sun, 12.0) * 0.18;
}

fn toneMap(color: vec3f) -> vec3f {
  let c = color / (color + vec3f(0.85)) * 1.85;
  return pow(clamp(c, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2));
}

struct DecOut {
  @builtin(position) pos: vec4f,
  @location(0) ndc: vec2f,
  // The sky at the four probe directions: up, down, the horizon toward and away from the sun.
  @location(1) @interpolate(flat) s0: vec3f,
  @location(2) @interpolate(flat) s1: vec3f,
  @location(3) @interpolate(flat) s2: vec3f,
  @location(4) @interpolate(flat) s3: vec3f,
};

@vertex
fn vertexMain(@builtin(vertex_index) i: u32) -> DecOut {
  let xy = vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
  var out: DecOut;
  out.pos = vec4f(xy, 0.0, 1.0);
  out.ndc = xy;
  let hs = view.lightDir.xz;
  let h = select(vec2f(1.0, 0.0), normalize(hs), length(hs) > 1e-5);
  let ce = cos(0.17453293);
  let se = sin(0.17453293);
  out.s0 = skyDome(vec3f(0.0, 1.0, 0.0));
  out.s1 = skyDome(vec3f(0.0, -1.0, 0.0));
  out.s2 = skyDome(vec3f(h.x * ce, se, h.y * ce));
  out.s3 = skyDome(vec3f(-h.x * ce, se, -h.y * ce));
  return out;
}

fn softplus(x: f32) -> f32 { return select(log(1.0 + exp(x)), x, x > 15.0); }

fn hashNoise(p: vec2u, t: u32) -> f32 {
  var h = (p.x * 0x8da6b343u) ^ (p.y * 0xd8163841u) ^ (t * 0xcb1ab31fu);
  h = (h ^ (h >> 16u)) * 0x7feb352du;
  h = (h ^ (h >> 15u)) * 0x846ca68bu;
  h = h ^ (h >> 16u);
  return f32(h >> 8u) / 16777216.0;
}

@fragment
fn fragmentMain(in: DecOut) -> @location(0) vec4f {
  let uv = vec2f(in.ndc.x, -in.ndc.y) * 0.5 + 0.5;
  let A = textureSampleLevel(featA, featSampler, uv, 0.0);
  let tau = A.x;
  if (tau < 1e-3) { discard; }
  let B = textureSampleLevel(featB, featSampler, uv, 0.0);
  let F0 = A.yzw / tau;
  let F1 = B / tau;
  let nearP = view.invViewProj * vec4f(in.ndc, 0.0, 1.0);
  let farP = view.invViewProj * vec4f(in.ndc, 1.0, 1.0);
  let dw = normalize(farP.xyz / farP.w - nearP.xyz / nearP.w);
  let sun = view.lightDir;
  // Pixel size: px per steradian at this target's resolution, against the training's reference.
  let fy = view.viewProj[1][1] * 0.5 * view.viewport.y;
  let pix = log(fy * fy / NS_SR_REF);
  ${w.pnoise
    ? "// The particles' glints here, coverage-weighted: they move with the spray.\n  let pn = textureSampleLevel(featC, featSampler, uv, 0.0).r / tau;\n  " +
      (w.pkind === "points" ? "let noise = log(0.05 + max(pn, 0.0));" : "let noise = 0.5 + 0.5 * clamp(pn, -1.0, 1.0);")
    : "// Fresh glints every simulated frame; still while paused.\n  let noise = hashNoise(vec2u(in.pos.xy), u32(view.time * 240.0));"}
  // Scattering angle (0: looking into the sun), and where it sits against the forward peak and both rainbows.
  let cosv = dot(sun, dw);
  let th = degrees(acos(clamp(cosv, -1.0, 1.0)));
  let o = decoder(array<f32, 22>(F0.x, F0.y, F0.z, F1.x, F1.y, F1.z, F1.w, log(tau + 1e-4), pix, dw.x, dw.y, dw.z, sun.x, sun.y, sun.z, cosv, noise,
    params.mist.x, params.mist.y, min(th / 10.0, 3.0), clamp((th - 138.0) / 2.0, -3.0, 3.0), clamp((th - 129.0) / 2.0, -3.0, 3.0)));
  let alpha = 1.0 - exp(-tau * softplus(o[7] + 1.0));
  let E = 0.7 * 3.14159265 * view.sunColor * params.sunBoost;
  var head = vec3f(softplus(o[0]), softplus(o[1]), softplus(o[2])) * 0.3;
  ${w.phys ? "head = softplus(o[8]) * textureSampleLevel(phaseTex, featSampler, th / 180.0, 0.0).rgb + head * 0.1;" : ""}
  let lin = head * E
    + 0.3 * (softplus(o[3]) * in.s0 + softplus(o[4]) * in.s1 + softplus(o[5]) * in.s2 + softplus(o[6]) * in.s3);
  // lin is the unpremultiplied radiance (the training's rgb / alpha); tone-mapped like the raymarch's output.
  return vec4f(toneMap(lin * view.exposure) * alpha, alpha);
}
`;
}

const PARAMS_WGSL = /* wgsl */ `
struct SprayParams {
  // The mist the model was conditioned on: log(droplets per particle / 100), log(median radius / 0.4 mm).
  mist: vec2f,
  // The sun's strength on the spray against Tide's (the sun term is linear in it): glints, glow and rainbows.
  sunBoost: f32,
  // 1: spray is drawn by its air (whitewater.ts AIR_SCALE), which fades it in and out; 0: by its kind alone.
  airFade: f32,
}`;

/** Spray look, inside the range the model was trained on: `droplets` 0..1 = 24..400 droplets per spray particle,
 * `size` 0..1 = their median radius 0.12..1 mm (log scales); `sunBoost` scales the sun on the spray (Tide's sun is
 * ~3x its sky; a clear day's is ~20x). */
export interface SpraySettings {
  droplets: number;
  size: number;
  sunBoost: number;
}

/** The two passes, their pipelines, and the half-resolution feature targets. */
export class NeuralSpray {
  readonly ready: Promise<void>;
  private featurePipeline: GPURenderPipeline | null = null;
  private decodePipeline: GPURenderPipeline | null = null;
  private targets: { a: GPUTexture; b: GPUTexture; c: GPUTexture | null; decode: GPUBindGroup } | null = null;
  /** The model's glints are carried by the particles (a third, one-channel feature target), not drawn per pixel. */
  private readonly pnoise: boolean;
  private featureGroup: { group: GPUBindGroup; depth: GPUTexture } | null = null;
  private readonly featView: GPUBuffer;
  private readonly sampler: GPUSampler;
  private readonly paramBuffer: GPUBuffer;
  private readonly phaseTexture: GPUTexture;
  /** Feature targets' size relative to the image. */
  scale = 0.5;
  settings: SpraySettings = { droplets: 0.5, size: 0.5, sunBoost: 3 };
  /** Draw spray by its eased air rather than its kind, which flips at the surface (see whitewater.ts AIR_SCALE). */
  airFade = true;

  constructor(
    private readonly device: GPUDevice,
    format: GPUTextureFormat,
    private readonly viewBuffer: GPUBuffer,
    private readonly viewScratch: ArrayBuffer,
    private readonly buffers: { positions: GPUBuffer; velocities: GPUBuffer; sprayList: GPUBuffer; sprayDraw: GPUBuffer },
    private readonly field: GPUTexture,
    private readonly fieldSampler: GPUSampler,
    weights: SprayWeights = SPRAY_WEIGHTS,
  ) {
    this.pnoise = weights.pnoise;
    // The feature pass has its own copy of the view uniforms: its viewport is the feature targets'.
    this.featView = device.createBuffer({ label: "neural spray view", size: viewBuffer.size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.sampler = device.createSampler({ magFilter: "linear", minFilter: "linear" });
    this.paramBuffer = device.createBuffer({ label: "neural spray params", size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    // The phase table (3 x bins) as a 1D rgba16float texture (filterable everywhere), sampled linearly.
    const bins = weights.phase_table[0]!.length;
    this.phaseTexture = device.createTexture({ label: "droplet phase", size: [bins], dimension: "1d", format: "rgba16float", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    const texels = new Uint16Array(bins * 4);
    for (let i = 0; i < bins; i++) for (let c = 0; c < 3; c++) texels[i * 4 + c] = toHalf(weights.phase_table[c]![i]!);
    device.queue.writeTexture({ texture: this.phaseTexture }, texels, { bytesPerRow: bins * 8 }, [bins]);
    const additive = { color: { srcFactor: "one", dstFactor: "one" }, alpha: { srcFactor: "one", dstFactor: "one" } } as const;
    const fm = device.createShaderModule({ label: "neural spray features", code: featureSource(weights) });
    const dm = device.createShaderModule({ label: "neural spray decode", code: decodeSource(weights) });
    this.ready = Promise.all([
      device.createRenderPipelineAsync({
        label: "neural spray features",
        layout: "auto",
        vertex: { module: fm, entryPoint: "vertexMain" },
        fragment: { module: fm, entryPoint: "fragmentMain", targets: [
          { format: "rgba16float", blend: additive },
          { format: "rgba16float", blend: additive },
          ...(weights.pnoise ? [{ format: "r16float", blend: additive } as const] : []),
        ] },
        primitive: { topology: "triangle-list" },
      }),
      device.createRenderPipelineAsync({
        label: "neural spray decode",
        layout: "auto",
        vertex: { module: dm, entryPoint: "vertexMain" },
        fragment: {
          module: dm,
          entryPoint: "fragmentMain",
          targets: [{ format, blend: { color: { srcFactor: "one", dstFactor: "one-minus-src-alpha" }, alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha" } } }],
        },
        primitive: { topology: "triangle-list" },
      }),
    ]).then(([f, d]) => {
      this.featurePipeline = f;
      this.decodePipeline = d;
    });
  }

  /** Draws the spray over `color` (already holding the raymarched image); `depth` is the raymarch's, stored. The
   * view uniforms (viewScratch) must already be packed for this frame at `color`'s size. */
  encode(encoder: GPUCommandEncoder, color: GPUTexture, depth: GPUTexture, profiler?: TimestampProfiler): void {
    if (!this.featurePipeline || !this.decodePipeline) return;
    const w = Math.max(1, Math.round(color.width * this.scale));
    const h = Math.max(1, Math.round(color.height * this.scale));
    if (!this.targets || this.targets.a.width !== w || this.targets.a.height !== h) {
      this.targets?.a.destroy();
      this.targets?.b.destroy();
      this.targets?.c?.destroy();
      const usage = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
      const a = this.device.createTexture({ label: "neural spray A", size: [w, h], format: "rgba16float", usage });
      const b = this.device.createTexture({ label: "neural spray B", size: [w, h], format: "rgba16float", usage });
      const c = this.pnoise ? this.device.createTexture({ label: "neural spray glints", size: [w, h], format: "r16float", usage }) : null;
      const decode = this.device.createBindGroup({
        layout: this.decodePipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.viewBuffer } },
          { binding: 1, resource: a.createView() },
          { binding: 2, resource: b.createView() },
          { binding: 3, resource: this.sampler },
          { binding: 4, resource: { buffer: this.paramBuffer } },
          { binding: 5, resource: this.phaseTexture.createView() },
          ...(c ? [{ binding: 6, resource: c.createView() }] : []),
        ],
      });
      this.targets = { a, b, c, decode };
    }
    if (!this.featureGroup || this.featureGroup.depth !== depth) {
      this.featureGroup = {
        depth,
        group: this.device.createBindGroup({
          layout: this.featurePipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.featView } },
            { binding: 1, resource: { buffer: this.buffers.positions } },
            { binding: 2, resource: { buffer: this.buffers.velocities } },
            { binding: 3, resource: { buffer: this.buffers.sprayList } },
            { binding: 4, resource: this.field.createView() },
            { binding: 5, resource: this.fieldSampler },
            { binding: 6, resource: depth.createView() },
            { binding: 7, resource: { buffer: this.paramBuffer } },
          ],
        }),
      };
    }
    const clamp01 = (v: number) => Math.min(1, Math.max(0, v));
    const nDrops = 24 * (400 / 24) ** clamp01(this.settings.droplets);
    const rMed = 0.12e-3 * (1 / 0.12) ** clamp01(this.settings.size);
    this.device.queue.writeBuffer(this.paramBuffer, 0, new Float32Array([Math.log(nDrops / 100), Math.log(rMed / 0.4e-3), this.settings.sunBoost, this.airFade ? 1 : 0]));
    // The feature pass's view: the same, at the feature targets' size.
    const scratch = this.viewScratch.slice(0);
    new Float32Array(scratch, VIEW.offsets.viewport, 2).set([w, h]);
    this.device.queue.writeBuffer(this.featView, 0, scratch);

    const fp = encoder.beginRenderPass({
      label: "neural spray features",
      timestampWrites: profiler?.timestampWrites("spray features"),
      colorAttachments: [
        { view: this.targets.a.createView(), loadOp: "clear", clearValue: { r: 0, g: 0, b: 0, a: 0 }, storeOp: "store" },
        { view: this.targets.b.createView(), loadOp: "clear", clearValue: { r: 0, g: 0, b: 0, a: 0 }, storeOp: "store" },
        ...(this.targets.c ? [{ view: this.targets.c.createView(), loadOp: "clear", clearValue: { r: 0, g: 0, b: 0, a: 0 }, storeOp: "store" } as const] : []),
      ],
    });
    fp.setPipeline(this.featurePipeline);
    fp.setBindGroup(0, this.featureGroup.group);
    fp.drawIndirect(this.buffers.sprayDraw, 0);
    fp.end();

    const dp = encoder.beginRenderPass({
      label: "neural spray decode",
      timestampWrites: profiler?.timestampWrites("spray decode"),
      colorAttachments: [{ view: color.createView(), loadOp: "load", storeOp: "store" }],
    });
    dp.setPipeline(this.decodePipeline);
    dp.setBindGroup(0, this.targets.decode);
    dp.draw(3);
    dp.end();
  }

  destroy(): void {
    this.targets?.a.destroy();
    this.targets?.b.destroy();
    this.targets?.c?.destroy();
    this.featView.destroy();
    this.paramBuffer.destroy();
    this.phaseTexture.destroy();
  }
}
