// LayerScene: a WebGPU renderer for nested solids of revolution ("layers") -- the
// engineering-cutaway view of any axisymmetric build (reactor blankets, pressure
// vessels, cryostats, rotating machinery, multilayer pipes).
//
//   - every layer is a lateral surface swept a full turn plus a cross-section cap;
//   - a toroidal cut-away wedge is clipped per pixel, staggered per layer by `cutRank`
//     so outer layers are cut back further (the classic onion cutaway), and closed with
//     caps placed on the wedge's two planes -- moving the cut costs nothing;
//   - a per-layer colour override is the field-overlay hook (a scalar per region);
//   - picking renders layer ids and world positions to an off-screen target and reads
//     back one texel, so inspection is exact whatever the geometry;
//   - optional additive "glow" layers (a plasma, a flame front) with a radial profile.
//
// Shading is a small PBR model (GGX + a procedural studio environment) written as
// linear HDR radiance into a 4x MSAA target resolved into the caller's view -- normally
// HdrPost's hdrView (@stonelab/render/post), which adds bloom and AgX tone mapping, the
// same chain the fire and liquid renderers use. A 1 m ground grid with a contact shadow
// gives scale. Nothing here is specific to any one machine.

import type { OrbitCamera } from "webgpu-compute-kit";
import { invert } from "webgpu-compute-kit";
import type { CapMesh, SurfaceMesh } from "./revolve.js";
import { colormapLut, type FieldRange, type GridField, type Rgb } from "./field.js";

export interface LayerLook {
  /** sRGB base colour. */
  baseColor: Rgb;
  metallic: number;
  roughness: number;
  /** sRGB emissive colour (times `emissiveStrength`). */
  emissive?: Rgb;
  emissiveStrength?: number;
  /** Fine surface pattern strength, 0..1 (brushed metal / tile grid / liquid sheen). */
  detail?: number;
}

export interface GlowSpec {
  /** Meridional centre and semi-axes of the radial profile, world units. */
  center: [number, number];
  radii: [number, number];
  color: Rgb;
  intensity: number;
  /** Profile exponent: (1 - rho^2)^peaking. */
  peaking: number;
}

export interface LayerSpec {
  id: string;
  look: LayerLook;
  /** Cut stagger multiplier: this layer's half-wedge is cut.halfWidth + rank * cut.stagger. */
  cutRank?: number;
  /** Draw the lateral surfaces as a translucent housing of this opacity (0..1); its cut faces
   * stay opaque and it is not pickable through its skin -- for outer structures that should
   * frame, not hide, what they enclose. */
  ghost?: number;
  /** Additive glow layer (drawn after the solids, not pickable). */
  glow?: GlowSpec;
}

export interface LayerGeometry {
  surface: SurfaceMesh;
  cap: CapMesh;
}

export interface CutState {
  enabled: boolean;
  /** Azimuth of the wedge centre (rad). */
  center: number;
  /** Half-angle of the innermost layers' wedge (rad). */
  halfWidth: number;
  /** Extra half-angle per cutRank (rad). */
  stagger: number;
}

export interface PickResult {
  id: string;
  /** World position of the picked surface point. */
  position: [number, number, number];
}

interface GpuLayer {
  spec: LayerSpec;
  pickId: number;
  visible: boolean;
  overrideColor: Rgb | null;
  shellVB: GPUBuffer;
  shellIB: GPUBuffer;
  shellCount: number;
  capVB: GPUBuffer;
  capIB: GPUBuffer;
  capCount: number;
  lineVB: GPUBuffer;
  lineCount: number;
}

const SAMPLES = 4;
const DRAW_STRIDE = 256;
const MAX_DRAWS = 512;
const FLAG_CLIP = 1, FLAG_FIELD = 2, FLAG_CAP = 4, FLAG_GRID = 8;

const SHADER = /* wgsl */ `
struct Frame {
  viewProj: mat4x4f,
  invViewProj: mat4x4f,
  eye: vec4f,        // xyz, time
  floorP: vec4f,     // floor y, footprint rmin, footprint rmax, grid spacing
  misc: vec4f,       // width, height, exposure, field-mode dim
  keyL: vec4f,       // key light dir (world), intensity
  fillL: vec4f,
  rimL: vec4f,
  accent: vec4f,     // highlight colour
};
struct Draw {
  base: vec4f,       // linear rgb, opacity
  emissive: vec4f,   // linear rgb, highlight amount
  params: vec4f,     // metallic, roughness, pick id, flags
  cut: vec4f,        // centre, half-width, enabled, cap azimuth
  capN: vec4f,       // cap normal (world), detail
  glow: vec4f,       // centre R, centre Z, radius R, radius Z
  glow2: vec4f,      // peaking, intensity
};
struct GridU {
  geo: vec4f,        // r0, z0, h (world units), active
  dims: vec4f,       // nr, nz, log scale, colour lateral surfaces
  range: vec4f,      // min, max
};
@group(0) @binding(0) var<uniform> F: Frame;
@group(1) @binding(0) var<uniform> D: Draw;
@group(2) @binding(0) var<uniform> G: GridU;
@group(2) @binding(1) var gridTex: texture_2d<f32>;
@group(2) @binding(2) var lutTex: texture_2d<f32>;

fn srgbToLin(c: vec3f) -> vec3f {
  return select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045));
}

/** Field colour at a world point from the (R, Z) grid overlay, or alpha 0 for none.
 * NaN-aware bilinear interpolation between cell centres (no nearest-cell blocks). */
fn gridValue(i: i32, j: i32) -> vec2f {
  // (value, 1 if it is a scored cell)
  if (i < 0 || j < 0 || i >= i32(G.dims.x) || j >= i32(G.dims.y)) { return vec2f(0.0); }
  let v = textureLoad(gridTex, vec2i(i, j), 0).r;
  return vec2f(v, select(0.0, 1.0, v == v));
}
fn gridColor(world: vec3f) -> vec4f {
  if (G.geo.w < 0.5) { return vec4f(0.0); }
  let R = length(world.xz);
  let fx = (R - G.geo.x) / G.geo.z - 0.5;
  let fz = (world.y - G.geo.y) / G.geo.z - 0.5;
  let i0 = i32(floor(fx));
  let j0 = i32(floor(fz));
  let tx = fx - f32(i0);
  let tz = fz - f32(j0);
  var acc = 0.0;
  var wsum = 0.0;
  for (var dj = 0; dj < 2; dj++) {
    for (var di = 0; di < 2; di++) {
      let gv = gridValue(i0 + di, j0 + dj);
      let v = gv.x;
      let ok = gv.y > 0.5 && (G.dims.z < 0.5 || v > 0.0);
      if (ok) {
        let w = select(1.0 - tx, tx, di == 1) * select(1.0 - tz, tz, dj == 1);
        // log fields interpolate in log space
        acc += w * select(v, log2(max(v, 1e-30)), G.dims.z > 0.5);
        wsum += w;
      }
    }
  }
  if (wsum < 0.2) { return vec4f(0.0); }
  let m = acc / wsum;
  var t = 0.0;
  if (G.dims.z > 0.5) {
    t = (m - log2(G.range.x)) / (log2(G.range.y) - log2(G.range.x));
  } else {
    t = (m - G.range.x) / (G.range.y - G.range.x);
  }
  let k = i32(clamp(t, 0.0, 1.0) * 255.0 + 0.5);
  return vec4f(srgbToLin(textureLoad(lutTex, vec2i(k, 0), 0).rgb), 1.0);
}

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) world: vec3f,
  @location(1) n: vec3f,
};

@vertex fn vs_shell(@location(0) p: vec3f, @location(1) n: vec3f) -> VOut {
  var o: VOut;
  o.world = p;
  o.n = n;
  o.pos = F.viewProj * vec4f(p, 1.0);
  return o;
}

fn capWorld(rz: vec2f) -> vec3f {
  let phi = D.cut.w;
  return vec3f(rz.x * cos(phi), rz.y, rz.x * sin(phi));
}

@vertex fn vs_cap(@location(0) rz: vec2f) -> VOut {
  var o: VOut;
  o.world = capWorld(rz);
  o.n = D.capN.xyz;
  o.pos = F.viewProj * vec4f(o.world, 1.0);
  return o;
}

@vertex fn vs_line(@location(0) rz: vec2f) -> VOut {
  var o: VOut;
  var w = capWorld(rz);
  // lift the outline off its cap toward the viewer (lines take no depth bias)
  let toEye = F.eye.xyz - w;
  w = w + normalize(toEye) * min(0.004, 0.0015 * length(toEye));
  o.world = w;
  o.n = D.capN.xyz;
  o.pos = F.viewProj * vec4f(w, 1.0);
  return o;
}

fn clipCut(world: vec3f) {
  if (D.cut.z > 0.5) {
    let phi = atan2(world.z, world.x);
    var d = phi - D.cut.x;
    d = d - 6.28318530718 * round(d / 6.28318530718);
    if (abs(d) < D.cut.y) { discard; }
  }
}

const PI = 3.14159265359;

fn envColor(dir: vec3f, rough: f32) -> vec3f {
  // studio: dark floor, soft gradient sky, two large softboxes and a rim strip
  let y = dir.y;
  let sky = mix(vec3f(0.030, 0.034, 0.042), vec3f(0.20, 0.22, 0.26), smoothstep(-0.15, 0.85, y));
  var c = sky;
  let w = 0.08 + 0.9 * rough * rough;
  let b1 = normalize(vec3f(0.55, 0.75, 0.35));
  let b2 = normalize(vec3f(-0.75, 0.35, -0.2));
  c += vec3f(1.6, 1.55, 1.45) * smoothstep(1.0 - 0.12 - w, 1.0 - 0.02, dot(dir, b1)) * (1.0 - 0.6 * rough);
  c += vec3f(0.45, 0.55, 0.75) * smoothstep(1.0 - 0.25 - w, 1.0 - 0.05, dot(dir, b2)) * (1.0 - 0.5 * rough);
  c += vec3f(0.25) * smoothstep(0.92 - w, 1.0, 1.0 - abs(y - 0.05)) * (1.0 - rough);
  return c;
}

fn envBrdf(f0: vec3f, nov: f32, rough: f32) -> vec3f {
  // Karis' analytic fit of the split-sum environment BRDF
  let c0 = vec4f(-1.0, -0.0275, -0.572, 0.022);
  let c1 = vec4f(1.0, 0.0425, 1.04, -0.04);
  let r = rough * c0 + c1;
  let a004 = min(r.x * r.x, exp2(-9.28 * nov)) * r.x + r.y;
  let ab = vec2f(-1.04, 1.04) * a004 + r.zw;
  return f0 * ab.x + ab.y;
}

fn ggx(n: vec3f, v: vec3f, l: vec3f, rough: f32, f0: vec3f) -> vec3f {
  let h = normalize(v + l);
  let noh = max(dot(n, h), 0.0);
  let nol = max(dot(n, l), 0.0);
  let nov = max(dot(n, v), 1e-3);
  let a = max(rough * rough, 0.002);
  let a2 = a * a;
  let dd = noh * noh * (a2 - 1.0) + 1.0;
  let D = a2 / (PI * dd * dd);
  let k = (rough + 1.0) * (rough + 1.0) / 8.0;
  let G = (nov / (nov * (1.0 - k) + k)) * (nol / (nol * (1.0 - k) + k));
  let Fr = f0 + (1.0 - f0) * pow(1.0 - max(dot(h, v), 0.0), 5.0);
  return D * G * Fr / (4.0 * nov) ;
}

fn hash2(p: vec2f) -> f32 {
  return fract(sin(dot(p, vec2f(127.1, 311.7))) * 43758.5453);
}

fn shade(world: vec3f, nIn: vec3f) -> vec4f {
  let v = normalize(F.eye.xyz - world);
  var n = normalize(nIn);
  if (dot(n, v) < 0.0) { n = -n; }
  let flags = u32(D.params.w + 0.5);
  var base = D.base.rgb;
  var metallic = D.params.x;
  var rough = D.params.y;
  let detail = D.capN.w;
  var fieldMode = (flags & 2u) != 0u;
  let isCap = (flags & 4u) != 0u;
  if ((flags & 8u) != 0u) {
    // a lateral surface lies on a cell boundary: sample half a cell inside its own solid
    // (shell normals point out of the solid), or neighbouring cells stripe it
    // and a layer thinner than a cell may land on empty cells, so step further in before giving up
    var gc = gridColor(world);
    if (!isCap && G.dims.w < 0.5) { gc = vec4f(0.0); }
    if (!isCap && G.dims.w > 0.5) {
      let inward = -normalize(nIn) * G.geo.z;
      // one full cell in first: a 2 cm mesh cell that is wholly inside the wall, not one that
      // straddles a 1 cm layer and the plasma, gives a smooth surface colour
      gc = gridColor(world + inward);
      if (gc.a == 0.0) { gc = gridColor(world + inward * 0.5); }
      if (gc.a == 0.0) { gc = gridColor(world + inward * 1.5); }
    }
    if (gc.a > 0.0) { base = gc.rgb; }
    fieldMode = true;
  }

  // surface detail: a faint tile grid on lateral surfaces, grain on caps
  // (derivatives taken up front: they need uniform control flow)
  let R = length(world.xz);
  let phi = atan2(world.z, world.x);
  let u = phi * R / 0.25;   // ~25 cm tiles
  let w = world.y / 0.25;
  let px = fwidth(u) + fwidth(w);
  if (detail > 0.0 && !fieldMode) {
    if (isCap) {
      let g = hash2(floor(vec2f(R, world.y) * 400.0));
      base *= 1.0 + detail * 0.06 * (g - 0.5);
    } else {
      let e = min(abs(fract(u) - 0.5), abs(fract(w) - 0.5));
      let seam = 1.0 - smoothstep(0.5 - 1.2 * px, 0.5 - 0.4 * px, 0.5 - e);
      let tileTint = hash2(floor(vec2f(u, w)));
      base *= 1.0 - detail * (0.22 * seam + 0.05 * tileTint);
      rough = clamp(rough + detail * 0.08 * (tileTint - 0.5), 0.04, 1.0);
    }
  }

  let nov = max(dot(n, v), 1e-3);
  var col = vec3f(0.0);
  if (fieldMode) {
    // a field colour must read true: mostly flat, with enough light to show form
    let kd = max(dot(n, F.keyL.xyz), 0.0);
    let fd = max(dot(n, F.fillL.xyz), 0.0);
    let hemi = 0.5 + 0.5 * n.y;
    col = base * (0.38 + 0.50 * kd + 0.12 * fd + 0.08 * hemi);
    col += 0.04 * ggx(n, v, F.keyL.xyz, 0.45, vec3f(0.04)) * F.keyL.w * kd;
  } else {
    let f0 = mix(vec3f(0.04), base, metallic);
    let diff = base * (1.0 - metallic);
    for (var i = 0; i < 3; i++) {
      var L = F.keyL;
      if (i == 1) { L = F.fillL; }
      if (i == 2) { L = F.rimL; }
      let nol = max(dot(n, L.xyz), 0.0);
      col += (diff / PI + ggx(n, v, L.xyz, rough, f0)) * nol * L.w;
    }
    let hemi = mix(vec3f(0.035, 0.032, 0.03), vec3f(0.16, 0.18, 0.22), 0.5 + 0.5 * n.y);
    col += diff * hemi;
    let r = reflect(-v, n);
    col += envColor(r, rough) * envBrdf(f0, nov, rough) * 0.9;
  }
  if (D.emissive.x + D.emissive.y + D.emissive.z > 0.0) { col += D.emissive.rgb; }
  // hover / selection: an accent fresnel rim plus a lift
  let hl = D.emissive.w;
  if (hl > 0.0) {
    let fr = pow(1.0 - nov, 2.0);
    col = col * (1.0 + 0.35 * hl) + F.accent.rgb * hl * (0.10 + 0.9 * fr);
  }
  return vec4f(col, D.base.a);
}

// output is linear HDR radiance; tone mapping is HdrPost's (AgX), downstream
// (a single NaN/Inf pixel would smear across the whole frame through the bloom chain)
fn tonemap(c: vec3f) -> vec3f {
  let x = c * F.misc.z;
  let ok = all(x == x) && all(abs(x) < vec3f(1e30));
  return select(vec3f(0.0), clamp(x, vec3f(0.0), vec3f(2e4)), ok);
}

@fragment fn fs_solid(in: VOut) -> @location(0) vec4f {
  clipCut(in.world);
  let c = shade(in.world, in.n);
  return vec4f(tonemap(c.rgb), 1.0);
}

@fragment fn fs_ghost(in: VOut) -> @location(0) vec4f {
  clipCut(in.world);
  let c = shade(in.world, in.n);
  let v = normalize(F.eye.xyz - in.world);
  let fr = pow(1.0 - abs(dot(normalize(in.n), v)), 3.0);
  let a = clamp(D.base.a * (0.55 + 1.6 * fr), 0.0, 0.85);
  return vec4f(tonemap(c.rgb), a);
}

@fragment fn fs_cap(in: VOut) -> @location(0) vec4f {
  let c = shade(in.world, in.n);
  return vec4f(tonemap(c.rgb), 1.0);
}

@fragment fn fs_line(in: VOut) -> @location(0) vec4f {
  let fieldMode = (u32(D.params.w + 0.5) & 2u) != 0u;
  var c = vec3f(0.02, 0.022, 0.026);
  if (fieldMode) { c = vec3f(0.0); }
  let hl = D.emissive.w;
  c = mix(c, F.accent.rgb * 1.4, clamp(hl, 0.0, 1.0));
  return vec4f(tonemap(c), 0.85);
}

@fragment fn fs_glow(in: VOut, @builtin(front_facing) ff: bool) -> @location(0) vec4f {
  clipCut(in.world);
  let v = normalize(F.eye.xyz - in.world);
  let n = normalize(in.n);
  let R = length(in.world.xz);
  let q = vec2f((R - D.glow.x) / D.glow.z, (in.world.y - D.glow.y) / D.glow.w);
  let rho2 = dot(q, q);
  let prof = pow(max(1.0 - rho2, 0.0), D.glow2.x);
  let isCap = (u32(D.params.w + 0.5) & 4u) != 0u;
  var I = 0.0;
  if (isCap) {
    I = prof;
  } else {
    let fr = 1.0 - abs(dot(n, v));
    I = 0.09 + 0.8 * pow(fr, 2.5);
  }
  let c = D.base.rgb * D.glow2.y * I;
  return vec4f(tonemap(c) * 0.9, 1.0);
}

struct PickOut { @location(0) id: u32, @location(1) pos: vec4f };

@fragment fn fs_pick_solid(in: VOut) -> PickOut {
  clipCut(in.world);
  return PickOut(u32(D.params.z + 0.5), vec4f(in.world, 1.0));
}
@fragment fn fs_pick_cap(in: VOut) -> PickOut {
  return PickOut(u32(D.params.z + 0.5), vec4f(in.world, 1.0));
}

// --- background: gradient, vignette, ground grid with contact shadow ---
struct BgOut { @builtin(position) pos: vec4f, @location(0) uv: vec2f };
@vertex fn vs_bg(@builtin(vertex_index) i: u32) -> BgOut {
  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  var o: BgOut;
  o.pos = vec4f(p[i], 0.0, 1.0);
  o.uv = p[i];
  return o;
}
@fragment fn fs_bg(in: BgOut) -> @location(0) vec4f {
  let uv = in.uv;
  let top = vec3f(0.060, 0.068, 0.085);
  let bot = vec3f(0.018, 0.020, 0.026);
  var c = mix(bot, top, smoothstep(-1.0, 1.0, uv.y));
  let vig = 1.0 - 0.35 * dot(uv * vec2f(0.8, 1.0), uv * vec2f(0.8, 1.0));
  c *= vig;
  // ground plane
  let a = F.invViewProj * vec4f(uv, 1.0, 1.0);
  let b = F.invViewProj * vec4f(uv, 0.0, 1.0);
  let pf = a.xyz / a.w;
  let pn = b.xyz / b.w;
  let dir = normalize(pf - pn);
  let fy = F.floorP.x;
  let t = (fy - F.eye.y) / min(dir.y, -1e-4);
  let p = F.eye.xyz + dir * t;
  let s = F.floorP.w;
  let g = p.xz / s;
  let fw = fwidth(g);
  let g5 = p.xz / (5.0 * s);
  let fw5 = fwidth(g5);
  if (dir.y < -1e-4 && F.eye.y > fy) {
    let r = length(p.xz);
    let gl = abs(fract(g - 0.5) - 0.5) / max(fw, vec2f(1e-4));
    let line = 1.0 - min(min(gl.x, gl.y), 1.0);
    let gl5 = abs(fract(g5 - 0.5) - 0.5) / max(fw5, vec2f(1e-4));
    let line5 = 1.0 - min(min(gl5.x, gl5.y), 1.0);
    let rmax = F.floorP.z;
    let fade = (1.0 - smoothstep(rmax * 1.2, rmax * 2.6, r)) * smoothstep(0.0, 0.25, -dir.y);
    var floorC = vec3f(0.030, 0.033, 0.040);
    floorC += vec3f(0.07, 0.08, 0.10) * line * 0.55 + vec3f(0.10, 0.12, 0.15) * line5 * 0.6;
    // contact shadow under the annular footprint
    let rmin = F.floorP.y;
    let inside = smoothstep(rmin * 0.7, rmin, r) * (1.0 - smoothstep(rmax, rmax * 1.35, r));
    floorC *= 1.0 - 0.75 * inside;
    c = mix(c, floorC, fade);
  }
  return vec4f(select(vec3f(0.0), c, all(c == c)), 1.0);
}
`;

function srgbToLinear(c: number): number {
  return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
}
function lin(c: Rgb): Rgb {
  return [srgbToLinear(c[0]), srgbToLinear(c[1]), srgbToLinear(c[2])];
}

export class LayerScene {
  readonly device: GPUDevice;
  readonly format: GPUTextureFormat;
  readonly cut: CutState = { enabled: true, center: Math.PI / 4, halfWidth: (35 * Math.PI) / 180, stagger: (7 * Math.PI) / 180 };
  /** Ground plane height and the annular footprint it shadows (world units). */
  floor = { y: -4, rmin: 0.5, rmax: 6, grid: 1 };
  exposure = 1.0;
  hovered: string | null = null;
  selected: string | null = null;
  /** True while a field overlay colours the layers (flat, legible shading). */
  fieldMode = false;
  accent: Rgb = [0.35, 0.85, 1.0];
  /** Multiplies every glow layer's intensity (e.g. fade a plasma in close-ups). */
  glowScale = 1;

  private layers = new Map<string, GpuLayer>();
  private order: string[] = [];
  private nextPickId = 1;
  private frameBuf: GPUBuffer;
  private drawBuf: GPUBuffer;
  private drawData = new Float32Array((DRAW_STRIDE / 4) * MAX_DRAWS);
  private frameBG: GPUBindGroup;
  private drawBG: GPUBindGroup;
  private pipes: Record<string, GPURenderPipeline> = {};
  private colorTex: GPUTexture | null = null;
  private depthTex: GPUTexture | null = null;
  private size: [number, number] = [0, 0];
  private pickBusy = false;
  private gridLayout!: GPUBindGroupLayout;
  private gridBuf!: GPUBuffer;
  private gridBG!: GPUBindGroup;
  private gridTextures: GPUTexture[] = [];
  private gridLayers = new Set<string>();

  /** `format`: the colour view render()/encode() resolves into (HdrPost's rgba16float). */
  constructor(device: GPUDevice, format: GPUTextureFormat = "rgba16float") {
    this.device = device;
    this.format = format;
    const module = device.createShaderModule({ code: SHADER, label: "layer-scene" });
    void module.getCompilationInfo().then((info) => {
      for (const m of info.messages) if (m.type === "error") console.error(`layer-scene WGSL ${m.lineNum}:${m.linePos} ${m.message}`);
    });
    this.frameBuf = device.createBuffer({ size: 256 + 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.drawBuf = device.createBuffer({ size: DRAW_STRIDE * MAX_DRAWS, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const frameLayout = device.createBindGroupLayout({
      entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } }],
    });
    const drawLayout = device.createBindGroupLayout({
      entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform", hasDynamicOffset: true, minBindingSize: 112 } }],
    });
    this.frameBG = device.createBindGroup({ layout: frameLayout, entries: [{ binding: 0, resource: { buffer: this.frameBuf } }] });
    this.drawBG = device.createBindGroup({ layout: drawLayout, entries: [{ binding: 0, resource: { buffer: this.drawBuf, size: 112 } }] });
    const gridLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "unfilterable-float" } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
      ],
    });
    this.gridLayout = gridLayout;
    this.gridBuf = device.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.setGridField(null);
    const layout = device.createPipelineLayout({ bindGroupLayouts: [frameLayout, drawLayout, gridLayout] });

    const shellBuffers: GPUVertexBufferLayout[] = [{
      arrayStride: 24,
      attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }, { shaderLocation: 1, offset: 12, format: "float32x3" }],
    }];
    const capBuffers: GPUVertexBufferLayout[] = [{ arrayStride: 8, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x2" }] }];
    const depth = (write: boolean): GPUDepthStencilState => ({ format: "depth24plus", depthWriteEnabled: write, depthCompare: "less-equal" });
    const ms: GPUMultisampleState = { count: SAMPLES };
    const target: GPUColorTargetState = { format };
    const additive: GPUColorTargetState = {
      format,
      blend: { color: { srcFactor: "one", dstFactor: "one", operation: "add" }, alpha: { srcFactor: "one", dstFactor: "one", operation: "add" } },
    };
    const alpha: GPUColorTargetState = {
      format,
      blend: { color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha", operation: "add" }, alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" } },
    };
    const mk = (label: string, vs: string, fs: string, buffers: GPUVertexBufferLayout[], prim: GPUPrimitiveState, targets: GPUColorTargetState[], dWrite: boolean, samples = SAMPLES) =>
      device.createRenderPipeline({
        label, layout,
        vertex: { module, entryPoint: vs, buffers },
        fragment: { module, entryPoint: fs, targets },
        primitive: prim,
        depthStencil: depth(dWrite),
        multisample: samples > 1 ? ms : undefined,
      });
    this.pipes.shell = mk("shell", "vs_shell", "fs_solid", shellBuffers, { topology: "triangle-list", cullMode: "back" }, [target], true);
    this.pipes.ghostShell = mk("ghost-shell", "vs_shell", "fs_ghost", shellBuffers, { topology: "triangle-list", cullMode: "back" }, [alpha], false);
    this.pipes.cap = mk("cap", "vs_cap", "fs_cap", capBuffers, { topology: "triangle-list", cullMode: "none" }, [target], true);
    this.pipes.line = mk("line", "vs_line", "fs_line", capBuffers, { topology: "line-list" }, [alpha], false);
    this.pipes.glowShell = mk("glow-shell", "vs_shell", "fs_glow", shellBuffers, { topology: "triangle-list", cullMode: "back" }, [additive], false);
    this.pipes.glowCap = mk("glow-cap", "vs_cap", "fs_glow", capBuffers, { topology: "triangle-list", cullMode: "none" }, [additive], false);
    const pickTargets: GPUColorTargetState[] = [{ format: "r32uint" }, { format: "rgba32float" }];
    this.pipes.pickShell = mk("pick-shell", "vs_shell", "fs_pick_solid", shellBuffers, { topology: "triangle-list", cullMode: "back" }, pickTargets, true, 1);
    this.pipes.pickCap = mk("pick-cap", "vs_cap", "fs_pick_cap", capBuffers, { topology: "triangle-list", cullMode: "none" }, pickTargets, true, 1);
    const bgLayout = device.createPipelineLayout({ bindGroupLayouts: [frameLayout] });
    this.pipes.bg = device.createRenderPipeline({
      label: "background", layout: bgLayout,
      vertex: { module, entryPoint: "vs_bg" },
      fragment: { module, entryPoint: "fs_bg", targets: [target] },
      primitive: { topology: "triangle-list" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "always" },
      multisample: ms,
    });
  }

  // ---------------------------------------------------------------- layers

  /** Adds a layer or replaces its geometry/look. Draw order follows first insertion. */
  setLayer(spec: LayerSpec, geom: LayerGeometry): void {
    const old = this.layers.get(spec.id);
    if (old) this.destroyBuffers(old);
    const d = this.device;
    const make = (data: ArrayBufferView, usage: number): GPUBuffer => {
      const size = Math.max(16, Math.ceil(data.byteLength / 4) * 4);
      const buf = d.createBuffer({ size, usage, mappedAtCreation: true });
      new Uint8Array(buf.getMappedRange()).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
      buf.unmap();
      return buf;
    };
    const s = geom.surface;
    const inter = new Float32Array((s.positions.length / 3) * 6);
    for (let i = 0, n = s.positions.length / 3; i < n; i++) {
      inter[6 * i] = s.positions[3 * i]!; inter[6 * i + 1] = s.positions[3 * i + 1]!; inter[6 * i + 2] = s.positions[3 * i + 2]!;
      inter[6 * i + 3] = s.normals[3 * i]!; inter[6 * i + 4] = s.normals[3 * i + 1]!; inter[6 * i + 5] = s.normals[3 * i + 2]!;
    }
    const V = GPUBufferUsage.VERTEX, I = GPUBufferUsage.INDEX;
    const layer: GpuLayer = {
      spec,
      pickId: old?.pickId ?? this.nextPickId++,
      visible: old?.visible ?? true,
      overrideColor: old?.overrideColor ?? null,
      shellVB: make(inter, V), shellIB: make(s.indices, I), shellCount: s.indices.length,
      capVB: make(geom.cap.points, V), capIB: make(geom.cap.indices, I), capCount: geom.cap.indices.length,
      lineVB: make(geom.cap.outline, V), lineCount: geom.cap.outline.length / 2,
    };
    this.layers.set(spec.id, layer);
    if (!old) this.order.push(spec.id);
  }

  removeLayer(id: string): void {
    const l = this.layers.get(id);
    if (!l) return;
    this.destroyBuffers(l);
    this.layers.delete(id);
    this.order = this.order.filter((x) => x !== id);
  }

  layerIds(): string[] {
    return [...this.order];
  }

  setVisible(id: string, visible: boolean): void {
    const l = this.layers.get(id);
    if (l) l.visible = visible;
  }

  isVisible(id: string): boolean {
    return this.layers.get(id)?.visible ?? false;
  }

  /** Field-overlay hook: an sRGB colour replacing the layer's material, or null. */
  setOverrideColor(id: string, color: Rgb | null): void {
    const l = this.layers.get(id);
    if (l) l.overrideColor = color;
  }

  setLook(id: string, look: LayerLook): void {
    const l = this.layers.get(id);
    if (l) l.spec = { ...l.spec, look };
  }

  /** Half-angle of the wedge cut out of a layer (rad), or 0 when uncut. */
  layerCutHalfWidth(id: string): number {
    const l = this.layers.get(id);
    if (!l || !this.cut.enabled) return 0;
    return this.cut.halfWidth + (l.spec.cutRank ?? 0) * this.cut.stagger;
  }

  private destroyBuffers(l: GpuLayer): void {
    for (const b of [l.shellVB, l.shellIB, l.capVB, l.capIB, l.lineVB]) b.destroy();
  }

  /** Field-overlay hook for mesh tallies: colours the listed layers by an (R, Z) grid field
   * wherever the grid has data (elsewhere they keep their override/material colour).
   * `surfaces: false` paints the cut faces only (lateral surfaces keep the override colour).
   * `scale` converts the grid's model units to world units (0.01 for cm -> m). */
  setGridField(field: GridField | null, range?: FieldRange, opts: { scale?: number; layers?: Iterable<string>; surfaces?: boolean } = {}): void {
    const d = this.device;
    for (const t of this.gridTextures) t.destroy();
    const g = field?.grid;
    const nr = g ? g.nr : 1, nz = g ? g.nz : 1;
    const tex = d.createTexture({ size: [nr, nz], format: "r32float", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    const data = field ? field.values : new Float32Array([NaN]);
    const bpr = nr * 4;
    d.queue.writeTexture({ texture: tex }, data as Float32Array<ArrayBuffer>, { bytesPerRow: bpr }, [nr, nz]);
    const lut = d.createTexture({ size: [256, 1], format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    d.queue.writeTexture({ texture: lut }, colormapLut(field?.colormap ?? "heat") as Uint8Array<ArrayBuffer>, { bytesPerRow: 1024 }, [256, 1]);
    this.gridTextures = [tex, lut];
    const s = opts.scale ?? 1;
    const r = range ?? { min: 1, max: 10 };
    d.queue.writeBuffer(this.gridBuf, 0, new Float32Array([
      g ? g.r0 * s : 0, g ? g.z0 * s : 0, g ? g.h * s : 1, field ? 1 : 0,
      nr, nz, field?.scale === "log" ? 1 : 0, opts.surfaces === false ? 0 : 1,
      r.min, r.max, 0, 0,
    ]));
    this.gridBG = d.createBindGroup({
      layout: this.gridLayout,
      entries: [{ binding: 0, resource: { buffer: this.gridBuf } }, { binding: 1, resource: tex.createView() }, { binding: 2, resource: lut.createView() }],
    });
    this.gridLayers = new Set(field ? opts.layers ?? this.order : []);
  }

  // ---------------------------------------------------------------- frame

  private ensureTargets(w: number, h: number): void {
    if (this.size[0] === w && this.size[1] === h && this.colorTex) return;
    this.colorTex?.destroy();
    this.depthTex?.destroy();
    this.colorTex = this.device.createTexture({ size: [w, h], format: this.format, sampleCount: SAMPLES, usage: GPUTextureUsage.RENDER_ATTACHMENT });
    this.depthTex = this.device.createTexture({ size: [w, h], format: "depth24plus", sampleCount: SAMPLES, usage: GPUTextureUsage.RENDER_ATTACHMENT });
    this.size = [w, h];
  }

  private writeFrame(camera: OrbitCamera, w: number, h: number): void {
    const vp = camera.viewProj(w / h);
    const inv = invert(vp) ?? new Float32Array(16);
    const { forward, right, up } = camera.basis();
    // lights ride with the camera so every view is lit the same way
    const dir = (x: number, y: number, z: number): [number, number, number] => {
      const v: [number, number, number] = [
        right[0] * x + up[0] * y - forward[0] * z,
        right[1] * x + up[1] * y - forward[1] * z,
        right[2] * x + up[2] * y - forward[2] * z,
      ];
      const l = Math.hypot(...v) || 1;
      return [v[0] / l, v[1] / l, v[2] / l];
    };
    const f = new Float32Array(80);
    f.set(vp, 0);
    f.set(inv, 16);
    const e = camera.eye;
    f.set([e[0], e[1], e[2], performance.now() / 1000], 32);
    f.set([this.floor.y, this.floor.rmin, this.floor.rmax, this.floor.grid], 36);
    f.set([w, h, this.exposure, 0], 40);
    f.set([...dir(-0.45, 0.75, 0.55), 3.0], 44);
    f.set([...dir(0.8, 0.15, 0.35), 0.9], 48);
    f.set([...dir(0.2, 0.5, -0.9), 1.4], 52);
    f.set([...lin(this.accent), 1], 56);
    this.device.queue.writeBuffer(this.frameBuf, 0, f);
  }

  /** Appends one draw's uniforms; returns its dynamic offset. */
  private draw(k: number, l: GpuLayer, opts: { cap?: boolean; capPhi?: number; capNormal?: [number, number, number]; clip: boolean }): number {
    const o = (k * DRAW_STRIDE) / 4;
    const d = this.drawData;
    const look = l.spec.look;
    const field = l.overrideColor !== null && !l.spec.glow;
    const base = lin(field ? l.overrideColor! : look.baseColor);
    d.set([...base, l.spec.ghost ?? 1], o);
    const em = look.emissive && !field ? lin(look.emissive).map((c) => c * (look.emissiveStrength ?? 1)) : [0, 0, 0];
    const hl = l.spec.id === this.selected ? 1 : l.spec.id === this.hovered ? 0.6 : 0;
    d.set([em[0]!, em[1]!, em[2]!, hl], o + 4);
    const flags = (opts.clip ? FLAG_CLIP : 0) | (field && this.fieldMode ? FLAG_FIELD : 0) | (opts.cap ? FLAG_CAP : 0) | (this.gridLayers.has(l.spec.id) && !l.spec.glow ? FLAG_GRID : 0);
    d.set([field ? 0 : look.metallic, field ? 0.6 : look.roughness, l.pickId, flags], o + 8);
    const hw = this.layerCutHalfWidth(l.spec.id);
    d.set([this.cut.center, hw, opts.clip && this.cut.enabled ? 1 : 0, opts.capPhi ?? 0], o + 12);
    const n = opts.capNormal ?? [0, 0, 0];
    d.set([n[0], n[1], n[2], look.detail ?? 0], o + 16);
    const g = l.spec.glow;
    d.set(g ? [g.center[0], g.center[1], g.radii[0], g.radii[1]] : [0, 0, 1, 1], o + 20);
    d.set(g ? [g.peaking, g.intensity * this.glowScale, 0, 0] : [1, 0, 0, 0], o + 24);
    if (g) d.set([...lin(g.color), 1], o);
    return k * DRAW_STRIDE;
  }

  /** The two cap planes of a layer's wedge: azimuth and the normal facing into the cut. */
  private capPlanes(l: GpuLayer): { phi: number; n: [number, number, number] }[] {
    if (!this.cut.enabled) return [];
    const hw = this.layerCutHalfWidth(l.spec.id);
    if (hw <= 0) return [];
    const a = this.cut.center + hw, b = this.cut.center - hw;
    return [
      { phi: a, n: [Math.sin(a), 0, -Math.cos(a)] },
      { phi: b, n: [-Math.sin(b), 0, Math.cos(b)] },
    ];
  }

  private drawable(l: GpuLayer): boolean {
    return l.visible && this.layerCutHalfWidth(l.spec.id) < Math.PI - 1e-4;
  }

  /** Records the frame into `enc`, resolving into `target` (a w x h view of `format`). */
  encode(enc: GPUCommandEncoder, target: GPUTextureView, w: number, h: number, camera: OrbitCamera): void {
    this.ensureTargets(w, h);
    this.writeFrame(camera, w, h);
    type Item = { pipe: string; l: GpuLayer; off: number; kind: "shell" | "cap" | "line" };
    const items: Item[] = [];
    let k = 0;
    const solids = this.order.map((id) => this.layers.get(id)!).filter((l) => this.drawable(l) && !l.spec.glow);
    const glows = this.order.map((id) => this.layers.get(id)!).filter((l) => this.drawable(l) && l.spec.glow);
    for (const l of solids) {
      if (!l.spec.ghost) items.push({ pipe: "shell", l, off: this.draw(k++, l, { clip: true }), kind: "shell" });
      for (const c of this.capPlanes(l)) {
        items.push({ pipe: "cap", l, off: this.draw(k++, l, { cap: true, capPhi: c.phi, capNormal: c.n, clip: false }), kind: "cap" });
        items.push({ pipe: "line", l, off: this.draw(k++, l, { cap: true, capPhi: c.phi, capNormal: c.n, clip: false }), kind: "line" });
      }
    }
    // translucent housings after everything opaque, innermost first (their front faces nest
    // outward, so that is far to near for anything seen from outside)
    for (const l of solids) if (l.spec.ghost) items.push({ pipe: "ghostShell", l, off: this.draw(k++, l, { clip: true }), kind: "shell" });
    for (const l of glows) {
      items.push({ pipe: "glowShell", l, off: this.draw(k++, l, { clip: true }), kind: "shell" });
      for (const c of this.capPlanes(l)) items.push({ pipe: "glowCap", l, off: this.draw(k++, l, { cap: true, capPhi: c.phi, capNormal: c.n, clip: false }), kind: "cap" });
    }
    this.device.queue.writeBuffer(this.drawBuf, 0, this.drawData, 0, (k * DRAW_STRIDE) / 4);

    const pass = enc.beginRenderPass({
      colorAttachments: [{ view: this.colorTex!.createView(), resolveTarget: target, loadOp: "clear", storeOp: "discard", clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
      depthStencilAttachment: { view: this.depthTex!.createView(), depthLoadOp: "clear", depthStoreOp: "discard", depthClearValue: 1 },
    });
    pass.setBindGroup(0, this.frameBG);
    pass.setPipeline(this.pipes.bg!);
    pass.draw(3);
    pass.setBindGroup(2, this.gridBG);
    for (const it of items) {
      pass.setPipeline(this.pipes[it.pipe]!);
      pass.setBindGroup(1, this.drawBG, [it.off]);
      if (it.kind === "shell") {
        pass.setVertexBuffer(0, it.l.shellVB);
        pass.setIndexBuffer(it.l.shellIB, "uint32");
        pass.drawIndexed(it.l.shellCount);
      } else if (it.kind === "cap") {
        pass.setVertexBuffer(0, it.l.capVB);
        pass.setIndexBuffer(it.l.capIB, "uint32");
        pass.drawIndexed(it.l.capCount);
      } else {
        pass.setVertexBuffer(0, it.l.lineVB);
        pass.draw(it.l.lineCount);
      }
    }
    pass.end();
  }

  // ---------------------------------------------------------------- picking

  /** The layer and world point under canvas pixel (x, y) (device pixels), or null.
   * Resolves to undefined if a previous pick is still in flight (callers just retry). */
  async pick(camera: OrbitCamera, x: number, y: number, width: number, height: number): Promise<PickResult | null | undefined> {
    if (this.pickBusy) return undefined;
    if (x < 0 || y < 0 || x >= width || y >= height) return null;
    this.pickBusy = true;
    const d = this.device;
    try {
      this.writeFrame(camera, width, height);
      // a 1x1 viewport-scissored render of the full-size view
      const idTex = d.createTexture({ size: [width, height], format: "r32uint", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
      const posTex = d.createTexture({ size: [width, height], format: "rgba32float", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
      const depth = d.createTexture({ size: [width, height], format: "depth24plus", usage: GPUTextureUsage.RENDER_ATTACHMENT });
      let k = 0;
      const items: { l: GpuLayer; off: number; cap: boolean }[] = [];
      for (const id of this.order) {
        const l = this.layers.get(id)!;
        if (!this.drawable(l) || l.spec.glow) continue;
        if (!l.spec.ghost) items.push({ l, off: this.draw(k++, l, { clip: true }), cap: false });
        for (const c of this.capPlanes(l)) items.push({ l, off: this.draw(k++, l, { cap: true, capPhi: c.phi, capNormal: c.n, clip: false }), cap: true });
      }
      d.queue.writeBuffer(this.drawBuf, 0, this.drawData, 0, (k * DRAW_STRIDE) / 4);
      const enc = d.createCommandEncoder();
      const pass = enc.beginRenderPass({
        colorAttachments: [
          { view: idTex.createView(), loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 0 } },
          { view: posTex.createView(), loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 0 } },
        ],
        depthStencilAttachment: { view: depth.createView(), depthLoadOp: "clear", depthStoreOp: "discard", depthClearValue: 1 },
      });
      pass.setScissorRect(x, y, 1, 1);
      pass.setBindGroup(0, this.frameBG);
      pass.setBindGroup(2, this.gridBG);
      for (const it of items) {
        pass.setPipeline(it.cap ? this.pipes.pickCap! : this.pipes.pickShell!);
        pass.setBindGroup(1, this.drawBG, [it.off]);
        if (it.cap) {
          pass.setVertexBuffer(0, it.l.capVB);
          pass.setIndexBuffer(it.l.capIB, "uint32");
          pass.drawIndexed(it.l.capCount);
        } else {
          pass.setVertexBuffer(0, it.l.shellVB);
          pass.setIndexBuffer(it.l.shellIB, "uint32");
          pass.drawIndexed(it.l.shellCount);
        }
      }
      pass.end();
      const rb = d.createBuffer({ size: 512, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      enc.copyTextureToBuffer({ texture: idTex, origin: [x, y] }, { buffer: rb, offset: 0, bytesPerRow: 256 }, [1, 1]);
      enc.copyTextureToBuffer({ texture: posTex, origin: [x, y] }, { buffer: rb, offset: 256, bytesPerRow: 256 }, [1, 1]);
      d.queue.submit([enc.finish()]);
      await rb.mapAsync(GPUMapMode.READ);
      const id = new Uint32Array(rb.getMappedRange(0, 4))[0]!;
      const p = new Float32Array(rb.getMappedRange(256, 16));
      const position: [number, number, number] = [p[0]!, p[1]!, p[2]!];
      rb.unmap();
      rb.destroy(); idTex.destroy(); posTex.destroy(); depth.destroy();
      if (!id) return null;
      for (const l of this.layers.values()) if (l.pickId === id) return { id: l.spec.id, position };
      return null;
    } finally {
      this.pickBusy = false;
    }
  }
}
