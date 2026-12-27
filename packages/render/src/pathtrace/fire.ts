// Path-traced fire (P-3, volumes first): the fire's own fields, as FireRenderer packs them, rendered
// by Monte Carlo path tracing instead of the realtime march. Offline only (film scripts).
//
// Light transport, per sample per pixel:
//   camera   thin lens (depth of field), the pixel jittered (antialiasing for free)
//   volume   smoke and mist scatter (Henyey-Greenstein) and absorb; flame emits (FireRenderer's
//            emission(): blackbody table x flame mask, sub-cell flame detail). Free paths are
//            sampled by regular tracking: a ray march that stops where the optical depth reaches
//            an exponential draw. The camera's own ray counts emission with its transmittance
//            all the way through (smooth flames); later rays only reach light through NEE.
//   lights   at every scattering vertex and ground hit: the sun (shadow ray through the smoke),
//            and the fire itself -- one of its light clusters (FireRenderer's, ~16^3 cells each,
//            position and W/sr) picked by power, with a shadow ray to a point in it. Fire light
//            reaching the smoke, the ground and the smoke again is all in the paths: no separate
//            gather, no light volumes.
//   ground   a Lambertian plane at y = 0 (bounces, sun, fire, fog with distance)
//   props    set dressing as boxes on the ground, each turned about y (containers, walls, poles): Lambertian,
//            lit and shadowed like the ground, and they cast shadows. The sim doesn't see them: keep them
//            outside the gas.
//   sky      FireRenderer's sky colours (the sun disk only on camera rays: elsewhere it is NEE)
//
// Units are the march's: emission() is radiance per metre, a cluster's intensity is emission x
// volume, irradiance from it at r is I / r^2. So a path-traced frame and a marched one of the
// same look sit at about the same exposure.
import type { FireRenderer } from "../fire/renderer.js";
import { EMISSION_WGSL, LUT_WGSL, MARCH_LIB_WGSL, MIST_WGSL, VIEW_WGSL } from "../fire/renderer.js";
import type { Mat4 } from "webgpu-compute-kit";
import { BRICK, BrickMajorants } from "./bricks.js";
import { MESH_WGSL, MeshBuffers, MeshScene, BuildingSet, containerPlacements, type Built, type BuildingProp, type ContainerProp, type WorldGas } from "./mesh.js";

export interface PathTraceSettings {
  /** Henyey-Greenstein anisotropy of smoke (soot scatters forward a little). */
  g: number;
  /** Scattering events and ground bounces per path. */
  bounces: number;
  /** Lens radius (m; 0 = pinhole) and the distance in focus (m). */
  aperture: number;
  focus: number;
  /** Ray-march steps in cells: the camera ray, later rays, shadow rays. */
  primaryStep: number;
  secondaryStep: number;
  shadowStep: number;
  /** Ground albedo (linear). */
  groundAlbedo: [number, number, number];
  /** Fog over the ground (1/m), towards the horizon colour. */
  fog: number;
  /** The sun's irradiance per unit of FireRenderer's sun colour x intensity. */
  sunScale: number;
  /** A sample's radiance is clamped to this (fireflies from rare long paths); 0 = no clamp. */
  clamp: number;
  /** Shutter open, as a share of the frame interval (0.5 = 180 degrees; 0 = no motion blur). Needs
   * the gas velocity (setVelocity). */
  shutter: number;
  /** Sub-cell detail: every volume lookup (camera, scattering and shadow rays, and the flame's light) is
   * moved by a two-octave noise field of this amplitude (m), its wavelength `warpScale` (m). Where the gas is
   * even nothing changes; at a billow's edge the iso-surfaces fold into wisps and curls finer than the grid,
   * which a close camera needs (5 cm cells are ~10 px at 5 m). World-anchored, drifting up slowly. 0 = off;
   * ~1-1.5 cells, at ~3 cells' wavelength. */
  warp: number;
  warpScale: number;
  /** Firefly filter: a pixel is clamped to this multiple of its brightest neighbour (0 = off). */
  despeckle: number;
  /** Set dressing: boxes standing on the ground (see Prop). */
  props: Prop[];
  /** Where the sim box's min corner sits in the world (m): a moving window's per-frame origin (cache
   * v2 `CacheFrame.origin`). Camera, ground, sun and props are in world space; the volume is placed
   * here. Smoke and flame detail noise is in world space, so it doesn't swim when the window moves. */
  origin: [number, number, number];
  /** Fire light on smoke and surfaces, a multiple of the physical value (a lighter's gain: the soot
   * around a real fireball's light clusters swallows more of their light than the eye expects). */
  fireLight: number;
  /** Smoke below this world height (m) is dust, not soot: it takes `dustAlbedo` instead of the look's smoke
   * albedo, blending over `dustFade` m above it. 0 = off. (A look with `vapour: "dust"` draws its dust channel
   * in `dustAlbedo` too, at any height.) */
  dustHeight: number;
  dustFade: number;
  dustAlbedo: [number, number, number];
  /** Smoke density as seen by the fire's own light, a multiple of the real one (a light's shadow
   * density): below 1 the fire's light escapes its soot and reaches the ground and the set. */
  fireShadow: number;
  /** Edge contrast of the smoke (a pyro shader's density ramp): below `smokeEdgeRef` (extinction, 1/m) the
   * smoke's extinction falls off as (sigma / ref)^smokeEdge, at and above it it's unchanged. Thin skins of
   * soot the grid smears over a few cells thin out faster than the cores, so billows read as crisp surfaces
   * with dark folds, not soft balls with a halo. 1 = linear (off); ~2-3 crisp. Never raises the extinction,
   * so the brick majorants still bound it. */
  smokeEdge: number;
  smokeEdgeRef: number;
  /** Skip empty space: rays walk the 8^3 brick majorants (pathtrace/bricks.ts) and step over bricks with
   * nothing in them. Inside occupied bricks the samples sit where they always did, so the image is the
   * same in expectation; off is for A/B timing. */
  skip: boolean;
  /** Free paths of later rays (after the camera ray's first scattering): "march" (regular tracking at
   * secondaryStep), "delta" (delta tracking against the brick majorants: unbiased, no step size) or
   * "auto" (per brick: delta where the majorant is thin, under one collision a step, else the march). */
  freePaths: "march" | "delta" | "auto";
  /** Shadow-ray transmittance: "march" (fixed steps at shadowStep) or "ratio" (ratio tracking against the
   * brick majorants, with Russian roulette once it is dim: unbiased, noisier per ray) or "auto" (per
   * brick, as freePaths). */
  shadows: "march" | "ratio" | "auto";
  /** Set dressing as meshes: modelled shipping containers (pathtrace/mesh.ts), weathered painted
   * steel with a glossy lobe. They light, shadow and occlude like the props. */
  containers: ContainerProp[];
  /** The brick mill (pathtrace/mesh.ts BuildingProp), with its windows' blast if any. */
  building?: BuildingProp;
}

/** A box on the ground: footprint centre `at` (x, z in m, sim box coordinates), `size` (width x, height,
 * depth z in m), turned `yaw` degrees about y, Lambertian `albedo` (linear; default concrete). */
export interface Prop {
  at: [number, number];
  size: [number, number, number];
  yaw?: number;
  albedo?: [number, number, number];
  /** Raised off the ground by this much (m). */
  lift?: number;
  /** Corrugation: rib spacing on the side faces (m; 0.28 for a shipping container), 0 = flat. */
  ribs?: number;
}

export const MAX_PROPS = 64;

export const DEFAULT_PATH_TRACE: PathTraceSettings = {
  g: 0.35,
  bounces: 6,
  aperture: 0,
  focus: 4,
  primaryStep: 0.6,
  secondaryStep: 1.5,
  shadowStep: 2,
  groundAlbedo: [0.16, 0.15, 0.14],
  fog: 0.015,
  sunScale: Math.PI,
  clamp: 40,
  shutter: 0.5,
  warp: 0,
  warpScale: 0.15,
  despeckle: 1.2,
  props: [],
  origin: [0, 0, 0],
  fireLight: 1,
  dustHeight: 0,
  dustFade: 1,
  dustAlbedo: [0.45, 0.38, 0.3],
  fireShadow: 1,
  smokeEdge: 1,
  smokeEdgeRef: 8,
  skip: true,
  freePaths: "auto",
  shadows: "auto",
  containers: [],
};

const WG = 8;

/** Cell-centred velocity (3 floats a cell, x fastest) -> the rgba16float volume the tracer filters. */
function velocityPackSource(dims: readonly number[]): string {
  return `
@group(0) @binding(0) var<storage, read> v: array<f32>;
@group(0) @binding(1) var out: texture_storage_3d<rgba16float, write>;
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) g: vec3u) {
  if (any(g >= vec3u(${dims[0]}u, ${dims[1]}u, ${dims[2]}u))) { return; }
  let i = 3u * (g.x + ${dims[0]}u * (g.y + ${dims[1]}u * g.z));
  textureStore(out, g, vec4f(v[i], v[i + 1u], v[i + 2u], 0.0));
}`;
}

function traceSource(): string {
  return `${VIEW_WGSL}${LUT_WGSL}
@group(0) @binding(0) var<uniform> V: View;
@group(0) @binding(1) var<uniform> lutInfo: Lut;
@group(0) @binding(2) var<storage, read> lut: array<vec4f>;
@group(0) @binding(3) var vol: texture_3d<f32>;
@group(0) @binding(4) var samp: sampler;
@group(0) @binding(5) var<uniform> P: Pt;
@group(0) @binding(6) var<storage, read> lights: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> accum: array<vec4f>;
@group(0) @binding(8) var velTex: texture_3d<f32>;
@group(0) @binding(9) var<storage, read> props: array<vec4f>; // per prop: centre + yaw (rad), half size, albedo
@group(0) @binding(10) var<storage, read> bricks: array<vec2f>; // per 8^3 brick: extinction bound (1/m), may emit
${MESH_WGSL}
@group(0) @binding(14) var<storage, read_write> feat: array<vec4f>; // denoiser features, 4 per pixel (P.trk.w)
${MARCH_LIB_WGSL}${EMISSION_WGSL}${MIST_WGSL}
struct Pt {
  lens: vec4f,    // aperture (m), focus (m), phase g, bounces
  steps: vec4f,   // primary, secondary, shadow step (cells), clamp
  ground: vec4f,  // albedo rgb, fog (1/m)
  misc: vec4f,    // width, height, lights, sample index
  light: vec4f,   // cluster size (m), sun scale, seed, total light power
  blur: vec4f,    // shutter (simulated seconds the shutter is open), props, detail warp (m), its wavelength (m)
  place: vec4f,   // the sim box's min corner in the world (m), fire light gain
  dust: vec4f,    // dust albedo rgb, height (m; 0 = off)
  dust2: vec4f,   // dust fade (m), fire shadow density, smoke edge power (1 = off), its reference extinction (1/m)
  grid: vec4f,    // bricks along x, y, z, brick size (m)
  trk: vec4f,     // skip empty bricks, free paths (0 march, 1 delta, 2 per brick), shadows (0 march, 1 ratio, 2 per brick), write features
  propLo: vec4f,  // all props' bounding box (world m)
  propHi: vec4f,
}

/** World point -> the volume's texture coordinates. */
fn uvwOf(p: vec3f) -> vec3f { return (p - P.place.xyz) / V.boxSize.xyz; }

// A walk through the brick grid along a ray (Amanatides & Woo): the current brick, the ray distance at
// which it leaves the brick through each axis' next face, and the distance between faces per axis.
struct Dda { c: vec3i, tm: vec3f, td: vec3f, st: vec3i }
fn ddaInit(ro: vec3f, rd: vec3f, t: f32) -> Dda {
  let B = P.grid.w;
  var d: Dda;
  d.c = clamp(vec3i(floor((ro + rd * t - P.place.xyz) / B)), vec3i(0), vec3i(P.grid.xyz) - 1);
  d.st = vec3i(sign(rd));
  let face = vec3f(d.c + max(d.st, vec3i(0))) * B + P.place.xyz;
  let still = d.st == vec3i(0);
  d.tm = select((face - ro) / rd, vec3f(1e30), still);
  d.td = select(abs(vec3f(B) / rd), vec3f(1e30), still);
  return d;
}
fn ddaExit(d: Dda) -> f32 { return min(min(d.tm.x, d.tm.y), d.tm.z); }
fn ddaStep(d: ptr<function, Dda>) {
  if ((*d).tm.x <= (*d).tm.y && (*d).tm.x <= (*d).tm.z) { (*d).c.x += (*d).st.x; (*d).tm.x += (*d).td.x; }
  else if ((*d).tm.y <= (*d).tm.z) { (*d).c.y += (*d).st.y; (*d).tm.y += (*d).td.y; }
  else { (*d).c.z += (*d).st.z; (*d).tm.z += (*d).td.z; }
}
fn brickAt(c: vec3i) -> vec2f {
  let n = vec3i(P.grid.xyz);
  if (any(c < vec3i(0)) || any(c >= n)) { return vec2f(0.0); }
  return bricks[u32(c.x + n.x * (c.y + n.y * c.z))];
}
// the next sample of a lattice t0 + k ds at or after t (skipping a brick keeps the march's own samples)
fn lattice(t: f32, end: f32, ds: f32) -> f32 { return select(t, t + ceil((end - t) / ds) * ds, t < end); }
// the first sample of the lattice t0 + k ds (k >= 0) at or after t. The per-brick marches below weight
// each sample by the stretch it stands for, clipped to the brick ([t, end) exactly, so the march and null
// tracking can hand over at any face); the lead-in up to the first sample goes with that sample.
fn latticeFrom(t0: f32, t: f32, ds: f32) -> f32 { return t0 + max(ceil((t - t0) / ds), 0.0) * ds; }
// tracking mode for a brick: true = null-collision (delta / ratio) tracking, false = the march. Mode 2
// picks per brick: null collisions cost one lookup per majorant mean free path, the march one per step,
// so the cheaper is whichever is longer. (Both are memoryless: they can hand over at any brick face.)
fn nullTracked(mode: f32, mj: f32, ds: f32) -> bool { return select(mode > 0.5, (mj * ds) < 1.0, (mode > 1.5)); }

// shutter motion blur: each path lives at its own moment in the shutter, blurT seconds from the
// frame; the fields there are the frame's, carried back along the gas velocity (first order)
var<private> blurT: f32;
fn at(p: vec3f) -> vec3f {
  let q = p + warpAt(p);
  if (P.blur.x <= 0.0) { return q; }
  return q - textureSampleLevel(velTex, samp, uvwOf(p), 0.0).xyz * blurT;
}
// sub-cell detail: a lookup's shift, two octaves of vector value noise (|shift| < 1.5 x P.blur.z; bricks.ts
// widens the majorants' reach by that)
fn warpAt(p: vec3f) -> vec3f {
  if (P.blur.z <= 0.0) { return vec3f(0.0); }
  let q = (p + V.detail.xyz + vec3f(0.0, -0.4 * V.eye.w, 0.0)) / P.blur.w;
  let a = vec3f(vnoise(q), vnoise(q + vec3f(17.1, 3.7, 9.3)), vnoise(q + vec3f(5.3, 21.7, 13.1))) - 0.5;
  let q2 = q * 2.17 + vec3f(31.0, 7.0, 19.0);
  let b = vec3f(vnoise(q2), vnoise(q2 + vec3f(17.1, 3.7, 9.3)), vnoise(q2 + vec3f(5.3, 21.7, 13.1))) - 0.5;
  return P.blur.z * 2.0 * (a + 0.5 * b);
}

// PCG (Jarzynski & Olano 2020)
var<private> rng: u32;
fn pcg(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
fn rand() -> f32 { rng = pcg(rng); return f32(rng >> 8u) / 16777216.0; }

fn boxHit(ro: vec3f, rd: vec3f) -> vec2f {
  let inv = 1.0 / rd;
  let t0 = (P.place.xyz - ro) * inv;
  let t1 = (P.place.xyz + V.boxSize.xyz - ro) * inv;
  let a = min(t0, t1);
  let b = max(t0, t1);
  return vec2f(max(max(max(a.x, a.y), a.z), 0.0), min(min(b.x, b.y), b.z));
}

// smoke thins out over the last few cells before the open sides and top (as the march does)
fn wallFade(uvw: vec3f) -> f32 {
  let wall = min(min(min(uvw.x, 1.0 - uvw.x), min(uvw.z, 1.0 - uvw.z)) * V.boxSize.x, (1.0 - uvw.y) * V.boxSize.y);
  return smoothstep(0.0, 6.0 * V.boxSize.w, wall);
}

/** Extinction (1/m) and albedo (rgb) at p from the packed sample s; detail on for camera and scattering rays. */
fn medium(p: vec3f, s: vec4f, t: f32, detail: bool) -> vec4f {
  let fade = wallFade(uvwOf(p));
  let smoke = max(s.z, 0.0);
  var d = 1.0;
  if (detail && smoke > 1e-4) { d = smokeDetail(p, t); }
  var sigmaSmoke = smoke * V.smoke.x * fade * d;
  // the density ramp: thin smoke thins out faster than the cores (never above the linear value)
  if (P.dust2.z > 1.0 && sigmaSmoke < P.dust2.w) { sigmaSmoke = P.dust2.w * pow(sigmaSmoke / P.dust2.w, P.dust2.z); }
  let sigmaMist = mistAt(s.y, s.x) * V.res.w * fade;
  let sigma = sigmaSmoke + sigmaMist;
  var smokeAlb = vec3f(V.smoke.y);
  if (P.dust.w > 0.0) { smokeAlb = mix(P.dust.rgb, smokeAlb, smoothstep(P.dust.w, P.dust.w + max(P.dust2.x, 1e-3), p.y)); }
  // (condensed steam is nearly white; a dry scene's dust channel takes the dust albedo)
  let mistAlb = select(vec3f(0.92), P.dust.rgb, V.groundMap.w < 0.0);
  return vec4f(sigma, (sigmaSmoke * smokeAlb + sigmaMist * mistAlb) / max(sigma, 1e-6));
}

fn emitAt(p: vec3f, s: vec4f, t: f32, fine: bool) -> vec3f {
  if (s.x < V.smoke.w + 300.0 && s.w < 0.01) { return vec3f(0.0); }
  let uvw = uvwOf(p);
  var sc = s;
  if (fine) { sc = sampleTricubic(uvw); }
  sc.x = flameDetail(p, sc.x, t);
  return emission(sc) * wallFade(uvw);
}

/** Transmittance from p along d over [0, tMax] through the smoke (coarse steps, no detail), its
 * density scaled by k (1 = physical; the fire's own light uses the fireShadow setting). */
fn shadow(p: vec3f, d: vec3f, tMax: f32, k: f32) -> f32 {
  if (P.blur.y > 0.0 && propHit(p, d, tMax).x < tMax) { return 0.0; }
  if (meshOccluded(p, d, tMax)) { return 0.0; }
  let h = boxHit(p, d);
  let t1 = min(h.y, tMax);
  if (t1 <= h.x) { return 1.0; }
  var g = ddaInit(p, d, h.x);
  let ds = P.steps.z * V.boxSize.w;
  let t0 = h.x + ds * rand();
  var T = 1.0;
  var t = h.x;
  for (var b = 0; b < 1024; b = b + 1) {
    let end = min(ddaExit(g), t1);
    let mj = brickAt(g.c).x * k;
    if (nullTracked(P.trk.z, mj, ds)) {
      // ratio tracking: tentative collisions at the brick's majorant, each scaling T by the null share
      if (mj > 0.0) {
        for (var i = 0; i < 1024; i = i + 1) {
          t = t - log(1.0 - rand()) / mj;
          if (t >= end) { break; }
          let q = at(p + d * t);
          let s = textureSampleLevel(vol, samp, uvwOf(q), 0.0);
          T = T * max(1.0 - k * medium(q, s, t, false).x / mj, 0.0);
          // Russian roulette once it is dim (unbiased: survivors carry twice the weight)
          if (T < 0.05) { if (rand() < 0.5) { return 0.0; } T = T * 2.0; }
        }
      }
    } else if (P.trk.x < 0.5 || mj > 0.0) {
      // the march, on one lattice for the whole ray
      var tau = 0.0;
      var x = latticeFrom(t0, t, ds);
      var lo = t;
      for (var i = 0; i < 4096; i = i + 1) {
        if (lo >= end || tau * k > 7.0) { break; }
        let xq = select(x, 0.5 * (lo + end), x >= end);
        let hi = min(x + ds, end);
        let q = at(p + d * xq);
        let s = textureSampleLevel(vol, samp, uvwOf(q), 0.0);
        tau = tau + medium(q, s, xq, false).x * (hi - lo);
        lo = hi;
        x = x + ds;
      }
      T = T * exp(-tau * k);
      if (T < 1e-3) { return T; }
    }
    if (end >= t1) { break; }
    t = end;
    ddaStep(&g);
  }
  return T;
}

// the nearest prop along ro + t rd within tMax: (t, normal), t = 1e30 for none
var<private> propIndex: u32;
fn propHit(ro: vec3f, rd: vec3f, tMax: f32) -> vec4f {
  var best = vec4f(1e30, 0.0, 1.0, 0.0);
  // (most rays -- up from the smoke towards the sun -- miss the whole set: one box test for them)
  let ib = 1.0 / rd;
  let b0 = (P.propLo.xyz - ro) * ib;
  let b1 = (P.propHi.xyz - ro) * ib;
  let bn = min(b0, b1);
  let bf = max(b0, b1);
  if (max(max(max(bn.x, bn.y), bn.z), 0.0) > min(min(min(bf.x, bf.y), bf.z), tMax)) { return best; }
  let n = u32(P.blur.y);
  for (var i = 0u; i < n; i = i + 1u) {
    let a = props[3u * i];
    let hs = props[3u * i + 1u].xyz;
    let c = cos(a.w);
    let sn = sin(a.w);
    let o = ro - a.xyz;
    let lo = vec3f(c * o.x - sn * o.z, o.y, sn * o.x + c * o.z);
    let ld = vec3f(c * rd.x - sn * rd.z, rd.y, sn * rd.x + c * rd.z);
    let inv = 1.0 / ld;
    let t0 = (-hs - lo) * inv;
    let t1 = (hs - lo) * inv;
    let mn = min(t0, t1);
    let mx = max(t0, t1);
    let tn = max(max(mn.x, mn.y), mn.z);
    let tf = min(min(mx.x, mx.y), mx.z);
    if (tn > 1e-4 && tn < tf && tn < min(tMax, best.x)) {
      var ln = vec3f(0.0, 0.0, -sign(ld.z));
      if (tn == mn.x) { ln = vec3f(-sign(ld.x), 0.0, 0.0); } else if (tn == mn.y) { ln = vec3f(0.0, -sign(ld.y), 0.0); }
      best = vec4f(tn, c * ln.x + sn * ln.z, ln.y, -sn * ln.x + c * ln.z);
      propIndex = i;
    }
  }
  return best;
}

// paint with grime: blotches, rain streaks running down (stretched noise), darker towards the ground
fn propAlbedoAt(p: vec3f) -> vec3f {
  let a = props[3u * propIndex];
  let base = props[3u * propIndex + 2u].rgb;
  let n = vnoise(p * 1.3) * 0.5 + vnoise(p * 6.0) * 0.3 + vnoise(p * 23.0) * 0.2;
  let streak = vnoise(vec3f(p.x * 4.0, p.y * 0.25, p.z * 4.0));
  let top = a.y + props[3u * propIndex + 1u].y;
  let rain = mix(1.0, 0.6 + 0.5 * streak, smoothstep(0.0, 0.6, (top - p.y) / max(top, 0.1)) * 0.8);
  let foot = mix(0.65, 1.0, smoothstep(0.0, 0.5, p.y));
  return base * (0.75 + 0.5 * n) * rain * foot;
}

// corrugated sides: the shading normal tilts along the face with the ribs
fn propShadingNormal(p: vec3f, n: vec3f) -> vec3f {
  let ribs = props[3u * propIndex + 1u].w;
  if (ribs <= 0.0 || abs(n.y) > 0.5) { return n; }
  let tg = normalize(cross(n, vec3f(0.0, 1.0, 0.0)));
  let u = dot(p - props[3u * propIndex].xyz, tg) / ribs;
  let w = fract(u);
  let slope = select(select(0.0, -0.6, w > 0.55 && w < 0.75), 0.6, w > 0.05 && w < 0.25);
  return normalize(n + tg * slope);
}

fn skyDiffuse(d: vec3f) -> vec3f {
  let h = clamp(d.y, 0.0, 1.0);
  return mix(V.skyHorizon.rgb, V.skyZenith.rgb, pow(h, 0.5));
}

fn sampleHG(w: vec3f, g: f32) -> vec3f {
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

fn cosineUp() -> vec3f {
  let r = sqrt(rand());
  let phi = 6.2831853 * rand();
  return vec3f(r * cos(phi), sqrt(max(1.0 - r * r, 0.0)), r * sin(phi));
}

fn groundAlbedoAt(p: vec3f, dist: f32) -> vec3f {
  let n = 0.5 + (vnoise(p * 0.7) - 0.5) * 0.7 + (vnoise(p * 3.0) - 0.5) * 0.5 + (vnoise(p * 11.0) - 0.5) * 0.35 / (1.0 + 0.5 * dist * dist / 100.0);
  return P.ground.rgb * (0.7 + 0.5 * n);
}

@compute @workgroup_size(${WG}, ${WG})
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let W = u32(P.misc.x);
  let H = u32(P.misc.y);
  if (gid.x >= W || gid.y >= H) { return; }
  rng = pcg(gid.x + W * gid.y + pcg(u32(P.misc.w) * 9781u + u32(P.light.z)));
  blurT = (rand() - 0.5) * P.blur.x;

  // camera ray through the jittered pixel, then the thin lens
  let ndc = vec2f((f32(gid.x) + rand()) / f32(W) * 2.0 - 1.0, 1.0 - (f32(gid.y) + rand()) / f32(H) * 2.0);
  let eye = V.eye.xyz;
  let mid = V.invViewProj * vec4f(ndc, 0.5, 1.0);
  var rd = normalize(mid.xyz / mid.w - eye);
  let c0 = V.invViewProj * vec4f(0.0, 0.0, 0.5, 1.0);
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

  let sunDir = normalize(V.sunDir.xyz);
  let sunE = V.sunColor.rgb * V.sunDir.w * P.light.y;
  let g = P.lens.z;
  let bounces = i32(P.lens.w);
  var L = vec3f(0.0);
  var thr = vec3f(1.0);
  var primary = true;
  // denoiser features (camera ray): its emission, first-scatter albedo, surface normal, and the
  // depth, gas velocity and opacity its transmittance falls off over
  let fOn = P.trk.w > 0.5;
  var E = vec3f(0.0);
  var fAlb = vec3f(0.0);
  var fNrm = vec3f(0.0);
  var Tend = 1.0;
  var dSum = 0.0;
  var vSum = vec3f(0.0);
  // the first surface's own velocity (m/s; set by whatever moves it, e.g. debris meshes), and whether
  // the camera ray reached a surface at all (sky has no motion to carry)
  var fSurfV = vec3f(0.0);
  var fSurf = false;
  // the bounce whose hit writes the features: the first, or past any glass the camera ray went straight through
  var fFirst = 0;
  var fDist = 0.0; // how far the camera ray had come at the start of that bounce
  var tBack = 1e4;
  for (var bounce = 0; bounce <= bounces; bounce = bounce + 1) {
    var tGround = 1e30;
    if (V.skyZenith.w > 0.5 && rd.y < 0.0) { tGround = -ro.y / rd.y; }
    var nrm = vec3f(0.0, 1.0, 0.0);
    var onProp = false;
    if (P.blur.y > 0.0) {
      let ph = propHit(ro, rd, tGround);
      if (ph.x < tGround) { tGround = ph.x; nrm = ph.yzw; onProp = true; }
    }
    var onMesh = false;
    let mt = meshHit(ro, rd, tGround);
    if (mt < tGround) { tGround = mt; onMesh = true; onProp = false; }
    let onGlass = onMesh && meshHitGlass();
    let h = boxHit(ro, rd);
    let tExit = min(h.y, tGround);
    var scattered = false;
    var xs = vec3f(0.0);
    var albedo = vec3f(0.0);
    if (tExit > h.x && !primary && P.trk.y > 0.5) {
      // per brick, delta tracking (tentative collisions at the brick's majorant, real with odds
      // sigma / majorant) or the march to an exponential draw of optical depth, fresh in each brick
      let ds = P.steps.y * V.boxSize.w;
      let t0 = h.x + ds * rand();
      var g = ddaInit(ro, rd, h.x);
      var t = h.x;
      for (var b = 0; b < 1024; b = b + 1) {
        let end = min(ddaExit(g), tExit);
        let mj = brickAt(g.c).x;
        if (nullTracked(P.trk.y, mj, ds)) {
          if (mj > 0.0) {
            for (var i = 0; i < 1024; i = i + 1) {
              t = t - log(1.0 - rand()) / mj;
              if (t >= end) { break; }
              let p = ro + rd * t;
              let pm = at(p);
              let m = medium(pm, textureSampleLevel(vol, samp, uvwOf(pm), 0.0), t, true);
              if (rand() * mj < m.x) { scattered = true; xs = p; albedo = m.yzw; break; }
            }
          }
        } else if (P.trk.x < 0.5 || mj > 0.0) {
          let tgt = -log(1.0 - rand());
          var tau = 0.0;
          var x = latticeFrom(t0, t, ds);
          var lo = t;
          for (var i = 0; i < 4096; i = i + 1) {
            if (lo >= end) { break; }
            let xq = select(x, 0.5 * (lo + end), x >= end);
            let hi = min(x + ds, end);
            let p = ro + rd * xq;
            let pm = at(p);
            let m = medium(pm, textureSampleLevel(vol, samp, uvwOf(pm), 0.0), xq, true);
            tau = tau + m.x * (hi - lo);
            if (tau >= tgt) { scattered = true; xs = p; albedo = m.yzw; break; }
            lo = hi;
            x = x + ds;
          }
        }
        if (scattered || end >= tExit) { break; }
        t = end;
        ddaStep(&g);
      }
    } else if (tExit > h.x) {
      // regular tracking: a march at a fixed stride that stops where the optical depth reaches an
      // exponential draw; bricks with nothing to absorb (or, for the camera ray, to emit) are stepped over
      let ds = select(P.steps.y, P.steps.x, primary) * V.boxSize.w;
      var t = h.x + ds * rand();
      let tgt = -log(1.0 - rand());
      var tau = 0.0;
      var Tcam = 1.0;
      var g = ddaInit(ro, rd, h.x);
      var done = false;
      for (var b = 0; b < 1024; b = b + 1) {
        let end = min(ddaExit(g), tExit);
        let bk = brickAt(g.c);
        if (P.trk.x < 0.5 || bk.x > 0.0 || (primary && bk.y > 0.0)) {
          for (var i = 0; i < 4096; i = i + 1) {
            if (t >= end) { break; }
            let p = ro + rd * t;
            let pm = at(p);
            let s = textureSampleLevel(vol, samp, uvwOf(pm), 0.0);
            let m = medium(pm, s, t, true);
            if (primary) {
              // the camera ray: emission weighted by its transmittance, the whole way through
              let e = thr * Tcam * emitAt(pm, s, t, true) * ds;
              L = L + e;
              E = E + e;
              if (!scattered && tau + m.x * ds >= tgt) { scattered = true; xs = p; albedo = m.yzw; }
              let Tn = Tcam * exp(-m.x * ds);
              if (fOn && m.x > 0.0) {
                dSum = dSum + t * (Tcam - Tn);
                vSum = vSum + textureSampleLevel(velTex, samp, uvwOf(p), 0.0).xyz * (Tcam - Tn);
              }
              Tcam = Tn;
              if (Tcam < 0.002 && scattered) { done = true; break; }
            } else if (tau + m.x * ds >= tgt) { scattered = true; xs = p; albedo = m.yzw; done = true; break; }
            tau = tau + m.x * ds;
            t = t + ds;
          }
        } else { t = lattice(t, end, ds); }
        if (done || end >= tExit) { break; }
        ddaStep(&g);
      }
      if (primary) { Tend = select(Tcam, 0.0, done); }
    }
    if (bounce == fFirst && (scattered || !onGlass)) {
      if (scattered) { fAlb = albedo; }
      if (tGround < 1e29) { tBack = min(fDist + tGround, 1e4); fNrm = nrm; fSurf = true; }
    }
    if (scattered) {
      thr = thr * albedo;
      // the sun
      let ts = shadow(xs, sunDir, 1e30, 1.0);
      L = L + thr * sunE * hgPhase(dot(rd, sunDir), g) * ts;
      // the fire
      if (P.misc.z > 0.0) {
        let n = u32(P.misc.z);
        let u = rand();
        var lo = 0u;
        var hi = n - 1u;
        while (lo < hi) { let mi = (lo + hi) / 2u; if (lights[2u * mi].w < u) { lo = mi + 1u; } else { hi = mi; } }
        let a = lights[2u * lo];
        let b = lights[2u * lo + 1u];
        let xl = a.xyz + (vec3f(rand(), rand(), rand()) - 0.5) * P.light.x * 0.7;
        let dv = xl - xs;
        let r = length(dv);
        let dir = dv / max(r, 1e-6);
        let r2 = max(r * r, 0.25 * P.light.x * P.light.x);
        L = L + thr * P.place.w * b.rgb / (r2 * b.w) * hgPhase(dot(rd, dir), g) * shadow(xs, dir, r, P.dust2.y);
      }
      ro = xs;
      rd = sampleHG(rd, g);
      primary = false;
    } else if (tGround < 1e29) {
      let p = ro + rd * tGround;
      let fogT = exp(-tGround * P.ground.w);
      // (camera rays see the fog's in-scattering; later rays let it go)
      if (primary) { L = L + thr * (1.0 - fogT) * skyDiffuse(vec3f(rd.x, 0.0, rd.z)); }
      thr = thr * fogT;
      if (onMesh) {
        // a modelled surface: GGX + Lambert, NEE for the sun and the fire, then a BRDF-sampled bounce
        let sf = meshSurface(p, rd);
        if (sf.glass > 0.5) {
          // broken glass: its glints -- the sun and one fire light through a narrow GGX highlight (no diffuse)
          // -- before the pane's own mirror-or-through (whose mirror ray rarely finds a light this small)
          if (sf.rough > 0.0) {
            var gs = sf;
            gs.alb = vec3f(0.0);
            let wo = -rd;
            let x = p + sf.ng * 2e-3;
            let fs = brdfCos(gs, wo, sunDir);
            if (any(fs > vec3f(0.0))) { L = L + thr * fs * sunE * shadow(x, sunDir, 1e30, 1.0); }
            if (P.misc.z > 0.0) {
              let n = u32(P.misc.z);
              let u = rand();
              var lo = 0u;
              var hi = n - 1u;
              while (lo < hi) { let mi = (lo + hi) / 2u; if (lights[2u * mi].w < u) { lo = mi + 1u; } else { hi = mi; } }
              let a = lights[2u * lo];
              let b = lights[2u * lo + 1u];
              let xl = a.xyz + (vec3f(rand(), rand(), rand()) - 0.5) * P.light.x * 0.7;
              let dv = xl - x;
              let r = length(dv);
              let dir = dv / max(r, 1e-6);
              let r2 = max(r * r, 0.25 * P.light.x * P.light.x);
              let fl = brdfCos(gs, wo, dir);
              if (any(fl > vec3f(0.0))) { L = L + thr * fl * P.place.w * b.rgb / (r2 * b.w) * shadow(x, dir, r, P.dust2.y); }
            }
          }
          // a thin pane: a Fresnel mirror (n = 1.5), else straight through with its tint
          let c = abs(dot(rd, sf.n));
          let F = 0.04 + 0.96 * pow(1.0 - c, 5.0);
          if (rand() < F) {
            // a reflection: the pane itself is this sample's first surface (none further on)
            if (bounce == fFirst) { fAlb = sf.alb; fNrm = sf.n; fSurf = true; fSurfV = meshVelocity(p); tBack = min(fDist + tGround, 1e4); fFirst = -1; }
            ro = p + sf.ng * 2e-3; rd = reflect(rd, sf.n);
          }
          else { ro = p - sf.ng * 2e-3; thr = thr * sf.alb; if (bounce == fFirst) { fFirst = fFirst + 1; fDist = fDist + tGround; } }
          continue;
        }
        if (bounce == fFirst) { fAlb = sf.alb; fNrm = sf.n; fSurf = true; fSurfV = meshVelocity(p); }
        let wo = -rd;
        let x = p + sf.ng * 2e-3;
        let fs = brdfCos(sf, wo, sunDir);
        if (any(fs > vec3f(0.0))) { L = L + thr * fs * sunE * shadow(x, sunDir, 1e30, 1.0); }
        if (P.misc.z > 0.0) {
          let n = u32(P.misc.z);
          let u = rand();
          var lo = 0u;
          var hi = n - 1u;
          while (lo < hi) { let mi = (lo + hi) / 2u; if (lights[2u * mi].w < u) { lo = mi + 1u; } else { hi = mi; } }
          let a = lights[2u * lo];
          let b = lights[2u * lo + 1u];
          let xl = a.xyz + (vec3f(rand(), rand(), rand()) - 0.5) * P.light.x * 0.7;
          let dv = xl - x;
          let r = length(dv);
          let dir = dv / max(r, 1e-6);
          let r2 = max(r * r, 0.25 * P.light.x * P.light.x);
          let fl = brdfCos(sf, wo, dir);
          if (any(fl > vec3f(0.0))) { L = L + thr * fl * P.place.w * b.rgb / (r2 * b.w) * shadow(x, dir, r, P.dust2.y); }
        }
        let wi = brdfSample(sf, wo);
        let pdf = brdfPdf(sf, wo, wi);
        if (pdf <= 1e-6 || dot(wi, sf.ng) <= 0.0) { break; }
        thr = thr * brdfCos(sf, wo, wi) / pdf;
        ro = x;
        rd = wi;
        primary = false;
        if (bounce >= 2) {
          let q = clamp(max(thr.r, max(thr.g, thr.b)), 0.05, 1.0);
          if (rand() > q) { break; }
          thr = thr / q;
        }
        continue;
      }
      var alb = groundAlbedoAt(p, tGround);
      let x = p + nrm * 1e-3;
      if (onProp) { alb = propAlbedoAt(p); nrm = propShadingNormal(p, nrm); }
      if (bounce == fFirst) { fAlb = alb; fNrm = nrm; }
      if (dot(nrm, sunDir) > 0.0) { L = L + thr * alb * 0.31831 * sunE * dot(nrm, sunDir) * shadow(x, sunDir, 1e30, 1.0); }
      if (P.misc.z > 0.0) {
        let n = u32(P.misc.z);
        let u = rand();
        var lo = 0u;
        var hi = n - 1u;
        while (lo < hi) { let mi = (lo + hi) / 2u; if (lights[2u * mi].w < u) { lo = mi + 1u; } else { hi = mi; } }
        let a = lights[2u * lo];
        let b = lights[2u * lo + 1u];
        let xl = a.xyz + (vec3f(rand(), rand(), rand()) - 0.5) * P.light.x * 0.7;
        let dv = xl - x;
        let r = length(dv);
        let dir = dv / max(r, 1e-6);
        let r2 = max(r * r, 0.25 * P.light.x * P.light.x);
        let cl = dot(nrm, dir);
        if (cl > 0.0) { L = L + thr * alb * 0.31831 * cl * P.place.w * b.rgb / (r2 * b.w) * shadow(x, dir, r, P.dust2.y); }
      }
      thr = thr * alb;
      ro = x;
      let cu = cosineUp();
      let ta = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), abs(nrm.x) > 0.9);
      let tx = normalize(cross(nrm, ta));
      let tz = cross(tx, nrm);
      rd = normalize(tx * cu.x + nrm * cu.y + tz * cu.z);
      primary = false;
    } else {
      L = L + thr * select(skyDiffuse(rd), sky(rd), primary);
      break;
    }
    // Russian roulette after a few bounces
    if (bounce >= 2) {
      let q = clamp(max(thr.r, max(thr.g, thr.b)), 0.05, 1.0);
      if (rand() > q) { break; }
      thr = thr / q;
    }
  }
  if (P.steps.w > 0.0) {
    let m = max(L.r, max(L.g, L.b));
    if (m > P.steps.w) { L = L * (P.steps.w / m); E = E * (P.steps.w / m); }
  }
  let i = gid.x + W * gid.y;
  accum[i] = accum[i] + vec4f(L, 1.0);
  if (fOn) {
    // per sample sums: emission, its square's and the rest's luminance (variance), albedo and opacity,
    // normal and depth (transmittance-weighted, the background at what is left), velocity
    let lw = vec3f(0.2126, 0.7152, 0.0722);
    let le = dot(E, lw);
    let ls = dot(L - E, lw);
    let j = 4u * i;
    feat[j] = feat[j] + vec4f(E, ls * ls);
    feat[j + 1u] = feat[j + 1u] + vec4f(fAlb, 1.0 - Tend);
    feat[j + 2u] = feat[j + 2u] + vec4f(fNrm, dSum + Tend * tBack);
    // velocity: this sample's mean over what it sees, gas by its opacity and the surface by what is left
    let vw = (1.0 - Tend) + select(0.0, Tend, fSurf);
    let vm = select(vec3f(0.0), (vSum + select(vec3f(0.0), Tend * fSurfV, fSurf)) / max(vw, 1e-6), vw > 1e-6);
    feat[j + 3u] = feat[j + 3u] + vec4f(vm, le * le);
  }
}`;
}

// the tracer's per-pixel sums -> FEATURE_CHANNELS means (featureImage() on the GPU)
export const RESOLVE_FEATURES = /* wgsl */ `
@group(0) @binding(0) var<storage, read> accum: array<vec4f>;
@group(0) @binding(1) var<storage, read> feat: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> size: vec4u;
fn lum(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gi: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let i = gi.x + gi.y * nw.x * 64u;
  if (i >= size.x * size.y) { return; }
  let b = accum[i];
  let k = max(b.w, 1.0);
  let f0 = feat[4u * i];
  let f1 = feat[4u * i + 1u];
  let f2 = feat[4u * i + 2u];
  let f3 = feat[4u * i + 3u];
  let L = b.rgb / k;
  let E = f0.rgb / k;
  let ls = lum(L) - lum(E);
  let le = lum(E);
  var v = array<f32, 19>(L.r, L.g, L.b, E.r, E.g, E.b, f1.r / k, f1.g / k, f1.b / k, f1.w / k, f2.r / k, f2.g / k, f2.b / k, f2.w / k,
    f3.r / k, f3.g / k, f3.b / k, sqrt(max(f0.w / k - ls * ls, 0.0)), sqrt(max(f3.w / k - le * le, 0.0)));
  for (var c = 0u; c < 19u; c++) { out[i * 19u + c] = v[c]; }
}`;

export const RESOLVE = /* wgsl */ `
@group(0) @binding(0) var<storage, read> accum: array<vec4f>;
@group(0) @binding(1) var<uniform> size: vec4f;
struct VsOut { @builtin(position) pos: vec4f }
@vertex fn vs(@builtin(vertex_index) i: u32) -> VsOut {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
  var o: VsOut;
  o.pos = vec4f(p, 0.0, 1.0);
  return o;
}
@fragment fn fs(in: VsOut) -> @location(0) vec4f {
  let x = u32(in.pos.x);
  let y = u32(in.pos.y);
  let W = i32(size.x);
  let H = i32(size.y);
  let a = accum[x + u32(size.x) * y];
  let c = a.rgb / max(a.w, 1.0);
  if (size.z <= 0.0) { return vec4f(c, 1.0); }
  // fireflies: a lone pixel far brighter than every neighbour is a rare path, not detail -- clamp it
  // to the brightest neighbour (an edge or a flame has neighbours as bright and passes untouched)
  var hi = vec3f(0.0);
  for (var j = -1; j <= 1; j = j + 1) {
    for (var i = -1; i <= 1; i = i + 1) {
      if (i == 0 && j == 0) { continue; }
      let q = vec2i(clamp(i32(x) + i, 0, W - 1), clamp(i32(y) + j, 0, H - 1));
      let n = accum[u32(q.x) + u32(W) * u32(q.y)];
      hi = max(hi, n.rgb / max(n.w, 1.0));
    }
  }
  return vec4f(min(c, hi * size.z), 1.0);
}`;

/** A path-traced fire frame: prepare (the renderer's per-frame passes), then `samples` passes of one
 * sample per pixel accumulated, then resolve into an rgba16float target (HdrPost.hdrView). */
export class FirePathTracer {
  readonly settings: PathTraceSettings = structuredClone(DEFAULT_PATH_TRACE);
  private readonly trace: GPUComputePipeline;
  private readonly resolvePipe: GPURenderPipeline;
  private readonly uniform: GPUBuffer;
  private readonly resolveSize: GPUBuffer;
  private lights: GPUBuffer;
  private lightCap = 0;
  private accum: GPUBuffer | null = null;
  /** Write the denoiser's features (see readFeatures); takes effect at the next render. */
  features = false;
  private feat: GPUBuffer | null = null;
  private featOn = false;
  private featPipe: GPUComputePipeline | null = null;
  private featSize: GPUBuffer | null = null;
  private group: GPUBindGroup | null = null;
  private resolveGroup: GPUBindGroup | null = null;
  private width = 0;
  private height = 0;
  private lightCount = 0;
  private readonly clusterRead: GPUBuffer;
  private readonly countRead: GPUBuffer;
  private readonly velTex: GPUTexture;
  private velBuf: GPUBuffer | null = null;
  private velPack: { pipeline: GPUComputePipeline; group: GPUBindGroup } | null = null;
  private hasVelocity = false;
  private readonly propBuf: GPUBuffer;
  private readonly bricks: BrickMajorants;
  private readonly meshBuf: MeshBuffers;
  private meshKey = "";
  private meshCache = new Map<string, Built>();
  private buildingSet: BuildingSet | null = null;

  constructor(private readonly device: GPUDevice, private readonly renderer: FireRenderer) {
    const code = traceSource();
    const module = device.createShaderModule({ code, label: "fire path trace" });
    this.trace = device.createComputePipeline({ layout: "auto", compute: { module, entryPoint: "main" }, label: "fire path trace" });
    const rmod = device.createShaderModule({ code: RESOLVE, label: "path trace resolve" });
    this.resolvePipe = device.createRenderPipeline({
      layout: "auto",
      vertex: { module: rmod, entryPoint: "vs" },
      fragment: { module: rmod, entryPoint: "fs", targets: [{ format: "rgba16float" }] },
      primitive: { topology: "triangle-list" },
      label: "path trace resolve",
    });
    const dims = renderer.sim.solver.grid.dims;
    this.velTex = device.createTexture({ size: [...dims], dimension: "3d", format: "rgba16float", usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING, label: "path trace velocity" });
    this.uniform = device.createBuffer({ size: 208, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: "path trace" });
    this.resolveSize = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.lights = this.makeLights(64);
    this.propBuf = device.createBuffer({ size: MAX_PROPS * 48, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label: "path trace props" });
    this.meshBuf = new MeshBuffers(device);
    const { maxClusters } = renderer.pathTraceInputs();
    this.clusterRead = device.createBuffer({ size: maxClusters * 32, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    this.countRead = device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    this.bricks = new BrickMajorants(device, dims, renderer.sim.solver.grid.dx);
  }

  static async checkShader(device: GPUDevice): Promise<string[]> {
    const info = await device.createShaderModule({ code: traceSource() }).getCompilationInfo();
    return [...info.messages.filter((m) => m.type === "error").map((m) => `path trace:${m.lineNum}:${m.linePos} ${m.message}`), ...(await BrickMajorants.checkShader(device))];
  }

  private meshSetKey(): string { return JSON.stringify([this.settings.containers ?? [], this.settings.building ?? null]); }
  private buildingKey = "";
  /** The building set (built when the settings' building changes), or null. */
  building(): BuildingSet | null {
    const key = JSON.stringify(this.settings.building ?? null);
    if (key !== this.buildingKey) {
      this.buildingKey = key;
      this.buildingSet?.debris?.dispose();
      const t0 = performance.now();
      this.buildingSet = this.settings.building ? new BuildingSet(this.settings.building) : null;
      if (this.buildingSet) console.log(`building mesh: ${this.buildingSet.built.mesh.indices.length / 3} triangles, ${this.buildingSet.pieces.length} debris pieces, ${(performance.now() - t0).toFixed(0)} ms`);
    }
    return this.buildingSet;
  }

  /** Fly a blast's debris to sim time t through the gas (world frame): the host feeds each frame's gas
   * before rendering it (a frame left out is flown through still air). */
  advanceDebris(t: number, gas: WorldGas): void {
    this.building()?.advance(t, gas);
  }

  /** The gas velocity at cell centres (m/s, 3 floats a cell: cache.ts cellVelocity), for this
   * frame's motion blur; null turns the blur off. */
  setVelocity(cellVelocity: Float32Array | null): void {
    this.hasVelocity = !!cellVelocity;
    if (!cellVelocity) return;
    const d = this.device, dims = this.renderer.sim.solver.grid.dims;
    if (!this.velBuf) {
      this.velBuf = d.createBuffer({ size: dims[0] * dims[1] * dims[2] * 12, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label: "path trace velocity upload" });
      const module = d.createShaderModule({ code: velocityPackSource(dims) });
      const pipeline = d.createComputePipeline({ layout: "auto", compute: { module, entryPoint: "main" } });
      this.velPack = { pipeline, group: d.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: this.velBuf } }, { binding: 1, resource: this.velTex.createView() }] }) };
    }
    d.queue.writeBuffer(this.velBuf, 0, cellVelocity.buffer, cellVelocity.byteOffset, dims[0] * dims[1] * dims[2] * 12);
    const enc = d.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(this.velPack!.pipeline);
    pass.setBindGroup(0, this.velPack!.group);
    pass.dispatchWorkgroups(Math.ceil(dims[0] / 4), Math.ceil(dims[1] / 4), Math.ceil(dims[2] / 4));
    pass.end();
    d.queue.submit([enc.finish()]);
  }

  /** The velocity volume (rgba16float, m/s at cell centres), for a caller that fills it itself (a render
   * cache replay); turns the motion blur on. */
  velocityTexture(): GPUTexture {
    this.hasVelocity = true;
    return this.velTex;
  }

  private makeLights(n: number): GPUBuffer {
    this.lightCap = n;
    this.group = null;
    return this.device.createBuffer({ size: n * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label: "path trace lights" });
  }

  /** Renders one frame into `target` (rgba16float, width x height): `samples` samples per pixel. */
  /** `frameInterval`: simulated seconds between this frame and the next (the shutter's scale). */
  async render(target: GPUTextureView, width: number, height: number, viewProj: Mat4, eye: readonly number[], time: number, samples: number, seed = 0, frameInterval = 0): Promise<void> {
    const d = this.device;
    if (width !== this.width || height !== this.height) {
      this.accum?.destroy();
      this.accum = d.createBuffer({ size: width * height * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, label: "path trace accum" });
      [this.width, this.height] = [width, height];
      this.feat?.destroy();
      this.feat = null;
      this.group = null;
      this.resolveGroup = null;
    }
    // the renderer's per-frame passes, then its light clusters back to the CPU for a power CDF
    const inputs = this.renderer.pathTraceInputs();
    let enc = d.createCommandEncoder();
    this.renderer.preparePathTrace(enc, width, height, viewProj, eye, time);
    this.bricks.encode(enc, inputs.view, inputs.vol, this.velTex, this.hasVelocity ? (this.settings.shutter * frameInterval) / 2 : 0, 1.5 * this.settings.warp);
    enc.copyBufferToBuffer(inputs.counter, 0, this.countRead, 0, 16);
    enc.copyBufferToBuffer(inputs.clusters, 0, this.clusterRead, 0, inputs.maxClusters * 32);
    enc.clearBuffer(this.accum!);
    if (!this.feat || this.featOn !== this.features) {
      this.feat?.destroy();
      this.feat = d.createBuffer({ size: this.features ? width * height * 64 : 64, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST, label: "path trace features" });
      this.featOn = this.features;
      this.group = null;
    }
    if (this.features) enc.clearBuffer(this.feat);
    d.queue.submit([enc.finish()]);
    await Promise.all([this.countRead.mapAsync(GPUMapMode.READ), this.clusterRead.mapAsync(GPUMapMode.READ)]);
    const n = Math.min(new Uint32Array(this.countRead.getMappedRange())[0]!, inputs.maxClusters);
    const c = new Float32Array(this.clusterRead.getMappedRange().slice(0, n * 32));
    this.countRead.unmap();
    this.clusterRead.unmap();
    const lum = (i: number) => 0.2126 * c[i * 8 + 4]! + 0.7152 * c[i * 8 + 5]! + 0.0722 * c[i * 8 + 6]!;
    let total = 0;
    for (let i = 0; i < n; i++) total += Math.max(lum(i), 0);
    const data = new Float32Array(Math.max(n, 1) * 8);
    let acc = 0;
    const o = this.settings.origin;
    for (let i = 0; i < n; i++) {
      const p = Math.max(lum(i), 0) / (total || 1);
      acc += p;
      // (cluster positions are in box space: placed in the world)
      data.set([c[i * 8]! + o[0], c[i * 8 + 1]! + o[1], c[i * 8 + 2]! + o[2], i === n - 1 ? 1 : acc, c[i * 8 + 4]!, c[i * 8 + 5]!, c[i * 8 + 6]!, Math.max(p, 1e-12)], i * 8);
    }
    this.lightCount = total > 0 ? n : 0;
    if (n > this.lightCap) this.lights = this.makeLights(Math.max(n, this.lightCap * 2));
    d.queue.writeBuffer(this.lights, 0, data);

    // the mesh set, rebuilt when its description changes
    // (containers and the building are built once; a blast's windows and debris are posed every frame)
    const key = this.meshSetKey();
    const dynamic = !!this.settings.building?.blast;
    if (key !== this.meshKey || dynamic) {
      this.building();
      this.meshKey = key;
      const placed = containerPlacements(this.settings.containers ?? [], this.meshCache, (m) => console.log(m));
      if (this.buildingSet) {
        placed.push(this.buildingSet.placed(time));
        const dyn = this.buildingSet.dynamic(time);
        if (dyn) placed.push(dyn);
      }
      if (this.meshBuf.upload(MeshScene.assemble(placed))) this.group = null;
    }
    if (!this.group) {
      const entries: GPUBindGroupEntry[] = [{ buffer: inputs.view }, { buffer: inputs.lutInfo }, { buffer: inputs.lut }, inputs.vol.createView(), inputs.sampler, { buffer: this.uniform }, { buffer: this.lights }, { buffer: this.accum! }, this.velTex.createView(), { buffer: this.propBuf }, { buffer: this.bricks.buffer }].map((resource, binding) => ({ binding, resource }));
      entries.push({ binding: 11, resource: { buffer: this.meshBuf.nodes } }, { binding: 12, resource: { buffer: this.meshBuf.tris } }, { binding: 13, resource: { buffer: this.meshBuf.inst } });
      entries.push({ binding: 14, resource: { buffer: this.feat } });
      this.group = d.createBindGroup({ layout: this.trace.getBindGroupLayout(0), entries });
    }
    const s = this.settings;
    const grid = this.renderer.sim.solver.grid;
    const block = Math.ceil(grid.dims[0] / 12) * grid.dx;
    const u = new Float32Array(52);
    u.set([s.aperture, s.focus, s.g, s.bounces], 0);
    u.set([s.primaryStep, s.secondaryStep, s.shadowStep, s.clamp], 4);
    u.set([...s.groundAlbedo, s.fog], 8);
    u.set([width, height, this.lightCount, 0], 12);
    u.set([block, s.sunScale, seed, total], 16);
    const props = s.props.slice(0, MAX_PROPS);
    const pd = new Float32Array(Math.max(props.length, 1) * 12);
    props.forEach((p, i) => pd.set([p.at[0], (p.lift ?? 0) + p.size[1] / 2, p.at[1], ((p.yaw ?? 0) * Math.PI) / 180, p.size[0] / 2, p.size[1] / 2, p.size[2] / 2, p.ribs ?? 0, ...(p.albedo ?? [0.32, 0.31, 0.29]), 0], i * 12));
    d.queue.writeBuffer(this.propBuf, 0, pd);
    u.set([this.hasVelocity ? s.shutter * frameInterval : 0, props.length, s.warp, Math.max(s.warpScale, 1e-3)], 20);
    u.set([...s.origin, s.fireLight], 24);
    u.set([...s.dustAlbedo, s.dustHeight], 28);
    u.set([s.dustFade, s.fireShadow, s.smokeEdge, s.smokeEdgeRef], 32);
    u.set([...this.bricks.count, BRICK * grid.dx], 36);
    u.set([s.skip ? 1 : 0, ["march", "delta", "auto"].indexOf(s.freePaths), ["march", "ratio", "auto"].indexOf(s.shadows), this.featOn ? 1 : 0], 40);
    // all props' bounding box (a prop turned about y fits in its footprint's circumscribed circle)
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (const p of props) {
      const r = Math.hypot(p.size[0], p.size[2]) / 2, y0 = p.lift ?? 0;
      lo[0] = Math.min(lo[0]!, p.at[0] - r); lo[1] = Math.min(lo[1]!, y0); lo[2] = Math.min(lo[2]!, p.at[1] - r);
      hi[0] = Math.max(hi[0]!, p.at[0] + r); hi[1] = Math.max(hi[1]!, y0 + p.size[1]); hi[2] = Math.max(hi[2]!, p.at[1] + r);
    }
    if (!props.length) lo.fill(0), hi.fill(0);
    u.set([...lo, 0], 44);
    u.set([...hi, 0], 48);
    // one pass per submit (each with its own sample index), waiting every few so no queue runs long
    for (let k = 0; k < samples; k++) {
      u[15] = k;
      d.queue.writeBuffer(this.uniform, 0, u);
      enc = d.createCommandEncoder();
      const pass = enc.beginComputePass({ label: "fire path trace" });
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

  /** Encodes the last render's features as per-pixel means (featureImage() on the GPU) into `out`
   * (FEATURE_CHANNELS floats a pixel, row-major, width x height of that render). Needs `features` on. */
  encodeFeatures(encoder: GPUCommandEncoder, out: GPUBuffer): void {
    if (!this.featOn) throw new Error("encodeFeatures: render with features on");
    const d = this.device, n = this.width * this.height;
    if (!this.featPipe) {
      this.featPipe = d.createComputePipeline({ layout: "auto", compute: { module: d.createShaderModule({ code: RESOLVE_FEATURES, label: "path trace features" }), entryPoint: "main" } });
      this.featSize = d.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    }
    d.queue.writeBuffer(this.featSize!, 0, new Uint32Array([this.width, this.height, 0, 0]));
    const group = d.createBindGroup({ layout: this.featPipe.getBindGroupLayout(0), entries: [this.accum!, this.feat!, out, this.featSize!].map((buffer, binding) => ({ binding, resource: { buffer } })) });
    const pass = encoder.beginComputePass({ label: "path trace features" });
    pass.setPipeline(this.featPipe);
    pass.setBindGroup(0, group);
    const g = Math.ceil(n / 64);
    pass.dispatchWorkgroups(Math.min(g, 32768), Math.ceil(g / 32768));
    pass.end();
  }

  /** The last render's sums over its samples, per pixel (row-major from the top left): `beauty` 4 floats
   * (radiance rgb, samples), and with `features` on, `features` 16: emission rgb, luminance^2 of the rest;
   * first-hit albedo rgb, opacity; first-surface normal xyz, depth (m, transmittance-weighted, background
   * at 1e4 m for sky); velocity xyz (m/s: per sample, the mean of the gas's by its opacity and the first surface's by what is
   * left; sky counts as no motion),
   * luminance^2 of the emission. Divide by the sample count for means; the luminance squares give each
   * pixel's variance (E[x^2] - E[x]^2, with the means from the rgb sums). */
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
}

/** The channels of featureImage(), in order. */
export const FEATURE_CHANNELS = [
  "r", "g", "b", // radiance (mean)
  "er", "eg", "eb", // its emission along the camera ray (mean; the rest is scattered light)
  "ar", "ag", "ab", // first-hit albedo
  "alpha", // opacity along the camera ray (1 - transmittance to the background)
  "nx", "ny", "nz", // first-surface normal (0 for sky or gas)
  "depth", // m: transmittance-weighted, background at its hit (1e4 for sky)
  "vx", "vy", "vz", // velocity (m/s): gas by opacity, the first surface by what is left (debris; sky none)
  "sds", // per-sample standard deviation of the scattered light's luminance
  "sde", // ... of the emission's
] as const;

/** A readFeatures() result as per-pixel means: FEATURE_CHANNELS.length floats a pixel, row-major. */
export function featureImage(r: { width: number; height: number; beauty: Float32Array; features: Float32Array | null }): Float32Array {
  const n = r.width * r.height, C = FEATURE_CHANNELS.length, out = new Float32Array(n * C);
  const f = r.features;
  if (!f) throw new Error("featureImage: render with features on");
  for (let i = 0; i < n; i++) {
    const b = i * 4, q = i * 16, o = i * C, k = Math.max(r.beauty[b + 3]!, 1);
    const L = [r.beauty[b]! / k, r.beauty[b + 1]! / k, r.beauty[b + 2]! / k];
    const E = [f[q]! / k, f[q + 1]! / k, f[q + 2]! / k];
    const lum = (v: number[]) => 0.2126 * v[0]! + 0.7152 * v[1]! + 0.0722 * v[2]!;
    const alpha = f[q + 7]! / k;
    out.set(L, o);
    out.set(E, o + 3);
    out.set([f[q + 4]! / k, f[q + 5]! / k, f[q + 6]! / k, alpha], o + 6);
    out.set([f[q + 8]! / k, f[q + 9]! / k, f[q + 10]! / k, f[q + 11]! / k], o + 10);
    out.set([f[q + 12]! / k, f[q + 13]! / k, f[q + 14]! / k], o + 14);
    const ls = lum(L) - lum(E), le = lum(E);
    out[o + 17] = Math.sqrt(Math.max(f[q + 3]! / k - ls * ls, 0));
    out[o + 18] = Math.sqrt(Math.max(f[q + 15]! / k - le * le, 0));
  }
  return out;
}
