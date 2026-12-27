import { uniformStruct } from "webgpu-compute-kit";
import { oceanDetailWgsl, swellMapWgsl, swellWgsl, type Ocean, type SwellMapRect } from "@stonelab/physics/liquid/ocean";
import { WAKE_VIEW_VEC4S, wakeWgsl } from "@stonelab/physics/liquid/wakes";
import { seaInwardWgsl } from "@stonelab/physics/liquid/sea";
import { PARTICLE_TILE, TILE_WGSL, tileListWgsl } from "@stonelab/physics/liquid/particle-tiles";
import { prelude, WG, type ShaderConfig } from "@stonelab/physics/liquid/shaders";
import { PHYSICAL_SKY_WGSL } from "./sky.js";
import type { SolidField } from "@stonelab/physics/liquid/solids";
import { AIR_SCALE } from "@stonelab/physics/liquid/whitewater";

// WGSL for LiquidRenderer (renderer.ts): splatting particles into a density field, the
// raymarched liquid surface, and the single-ray pick.

export const RENDER_PARAMS = uniformStruct([
  ["dims", "vec3u"],
  ["voxel", "f32"],
  ["radius", "f32"],
  ["invFullDensity", "f32"],
  ["scale", "f32"],
  // White water: the foam accumulator's fixed-point sum to the field's foam channel (b).
  ["foamNorm", "f32"],
  // The slab of the field this pass builds (renderer.ts: a field too big for one storage buffer is
  // built in slabs along x): the density and foam buffers hold render voxels x in [slab.x, slab.y), and
  // the resolve writes 8-voxel block columns from slab.z on. One slab: (0, dims.x, 0).
  ["slab", "vec4u"],
] as const);

/** Density and foam buffer addressing within the pass's slab (RENDER_PARAMS.slab). */
const SLAB_WGSL = /* wgsl */ `
fn slabLo() -> vec3i { return vec3i(i32(rp.slab.x), 0, 0); }
fn slabHi() -> vec3i { return vec3i(i32(rp.slab.y), i32(rp.dims.y), i32(rp.dims.z)) - vec3i(1); }
fn inSlab(v: vec3i) -> bool { return all(v >= slabLo()) && all(v <= slabHi()); }
fn slabIndex(v: vec3i) -> u32 { return u32(v.x - i32(rp.slab.x)) + (rp.slab.y - rp.slab.x) * (u32(v.y) + rp.dims.y * u32(v.z)); }`;

export const VIEW = uniformStruct([
  ["invViewProj", "mat4x4f"],
  ["cameraPos", "vec3f"],
  ["iso", "f32"],
  ["domain", "vec3f"],
  ["voxel", "f32"],
  ["lightDir", "vec3f"],
  // 1 when white water is drawn (field.g and the spray sprites), else 0.
  ["whitewater", "f32"],
  // Interaction feedback: where the hand (or hover) is, and how strongly to highlight it.
  ["hand", "vec3f"],
  ["handRadius", "f32"],
  ["handGlow", "f32"],
  ["glassCount", "u32"],
  // The spray sprites (spraySource): projection, the target's size in pixels, and a
  // droplet's world radius.
  ["viewProj", "mat4x4f"],
  ["viewport", "vec2f"],
  ["sprayRadius", "f32"],
  // The sun pass's floor texture (sunlight.ts): where it starts on the floor (x, z) and its
  // size in meters.
  ["floorMin", "vec2f"],
  ["floorSize", "vec2f"],
  // The look (looks.ts): sky, sun, ground and water.
  ["sunColor", "vec3f"],
  ["sunGlow", "f32"],
  ["zenith", "vec3f"],
  ["glassBright", "f32"],
  ["horizon", "vec3f"],
  ["fog", "f32"],
  ["below", "vec3f"],
  ["floorKind", "f32"],
  ["ambient", "vec3f"],
  ["exposure", "f32"],
  ["floorA", "vec3f"],
  ["floorB", "vec3f"],
  ["groundA", "vec3f"],
  ["groundB", "vec3f"],
  ["absorption", "vec3f"],
  ["deep", "vec3f"],
  // The spray sprites' colour (display space): the look's light on white.
  ["sprayTint", "vec3f"],
  // The daylight sky (sky.ts), when skyModel = 1: Perez coefficients for (Y, x, y), the zenith
  // over F(0, sun), and the luminance scale.
  ["skyA", "vec3f"],
  ["skyModel", "f32"],
  ["skyB", "vec3f"],
  ["skyScale", "f32"],
  ["skyC", "vec3f"],
  ["skyD", "vec3f"],
  ["skyE", "vec3f"],
  ["skyZenith", "vec3f"],
  // The open sea beyond the tank (sea.ts, ocean.ts; seaOn 0: none): its still level, the
  // simulated time (its waves are the shader's constants), and the tank's place in it
  // (wrapped, ocean.ts wrapOrigin).
  ["seaOn", "f32"],
  ["seaLevel", "f32"],
  ["time", "f32"],
  ["seaOrigin", "vec2f"],
  // How much the simulated water shows (0..1): the open sea is drawn over it as it fades out
  // to move somewhere else, and in again once it has settled there (main.ts).
  ["tankPresence", "f32"],
] as const);

/** Uniforms for the single-ray pick kernel -- what is under the cursor. */
export const PICK = uniformStruct([
  ["origin", "vec3f"],
  ["iso", "f32"],
  ["direction", "vec3f"],
  ["voxel", "f32"],
  ["domain", "vec3f"],
] as const);

// Density-field sampling and tank intersection, shared by the raymarcher, the pick kernel and
// the sun pass (each binds a uniform named `view` with `domain` and `voxel`, the field and
// its sampler, and the block `occupancy`).
/** How far out to sea (m) the open sea's surface takes to let go of the simulated water's
 * height at the tank's edge (seaHeight; the sun pass uses the same surface). */
export const SEA_JOIN = 1;

/** How far out over the open sea (m) the sun pass traces the sea bed's light (sunlight.ts
 * sunLayout), and over how much of that, at its outer edge, it fades into the analytic
 * estimate (sunAt, openSun). The two look different -- the traced light is a sharp web of
 * caustics, the estimate soft -- so the change is made wide, and away from the tank's edge,
 * where it used to be: a straight line along the seam, seen from above. */
export const SEA_SUN_REACH = 1.2;
export const SEA_SUN_FADE = 0.7;

/** Over the first SEA_SEAM meters of the tank in from its sea sides, the simulated water's
 * surface is blended into the open sea's (seaField), fully at the side. */
export const SEA_SEAM = 0.4;
/** The seam's width for this ocean: its own (sea.waves.seam) or SEA_SEAM. */
export const seaSeam = (ocean: Ocean | null) => ocean?.seam ?? SEA_SEAM;

/** The density the renderer sees near the sea sides (`fn seaField(p, density) -> f32`
 * for FIELD_WGSL): blended, over SEA_SEAM, into a field whose surface is the open sea's
 * (`seaHeightNow` and `seaInward`, sea.ts, the includer's), so the simulated water's surface runs into the open
 * sea's at the tank's edge -- one surface, with no step, rather than two that meet where
 * they happen to. (A step of a few millimetres caught the sky along its edge: a bright line
 * wandering along the seam.) Below the open sea's surface its field rises to full over
 * three voxels, about as steeply as the splatted water's does. Across the seam the two surfaces'
 * heights are blended (the simulated one found per column, fieldColumnTop), so the seam's water
 * is a height field: no overhangs there. */
/** WGSL `fn seamInward(xz: vec2f) -> f32`: seaInward (the includer's, for the same `sides`),
 * but with each side's distance scaled to the seam width (seaSeam) by its own
 * (sea.waves.seamSides), so the seam's blends can be wider at one end of the tank than round
 * the camera. Without seamSides it is seaInward. */
export function seamInwardWgsl(ocean: Ocean | null, sides: number, domain: string): string {
  const per = ocean?.seamSides;
  if (!per) return `fn seamInward(xz: vec2f) -> f32 { return seaInward(xz); }`;
  const k = per.map((w) => (seaSeam(ocean) / Math.max(w, 1e-3)).toFixed(5));
  const terms = [
    sides & 1 ? `  d = min(d, xz.x * ${k[0]});` : "",
    sides & 8 ? `  d = min(d, ((${domain}).x - xz.x) * ${k[1]});` : "",
    sides & 4 ? `  d = min(d, xz.y * ${k[2]});` : "",
    sides & 32 ? `  d = min(d, ((${domain}).y - xz.y) * ${k[3]});` : "",
  ].filter(Boolean);
  return /* wgsl */ `
fn seamInward(xz: vec2f) -> f32 {
  var d = 1e9;
${terms.join("\n")}
  return d;
}`;
}

export function seaFieldWgsl(on: string, seam = SEA_SEAM): string {
  return /* wgsl */ `
// The simulated water's surface height in the column at xz: the first crossing of the field's iso
// level coming down from SEAM_BRACKET over the open sea's height there (sea), refined by bisection,
// or the sea's own height if there is none within SEAM_BRACKET below it. (A bisection over the
// tank's whole height assumed one crossing; in a narrow band's field, where the water under the band
// reads as air, and under a breaking crest, it found a different one column by column, and the seam
// drew blocks of water standing metres proud of the sea.)
const SEAM_BRACKET: f32 = 8.0;
fn fieldColumnTop(xz: vec2f, sea: f32) -> f32 {
  let inset = view.voxel * 2.0;
  let c = clamp(xz, vec2f(inset), view.domain.xz - vec2f(inset));
  let top = clamp(sea + SEAM_BRACKET, inset, view.domain.y - inset);
  let bottom = clamp(sea - SEAM_BRACKET, inset, view.domain.y - inset);
  let step = max(view.voxel * 1.5, (top - bottom) / 64.0);
  var hi = top;
  var y = top;
  var found = false;
  for (var i = 0; i < 64; i = i + 1) {
    y = max(hi - step, bottom);
    if (textureSampleLevel(field, fieldSampler, vec3f(c.x, y, c.y) / view.domain, 0.0).r > view.iso) { found = true; break; }
    hi = y;
    if (y <= bottom) { break; }
  }
  if (!found) { return sea; }
  var lo = y;
  for (var i = 0; i < 8; i = i + 1) {
    let mid = 0.5 * (lo + hi);
    let d = textureSampleLevel(field, fieldSampler, vec3f(c.x, mid, c.y) / view.domain, 0.0).r;
    if (d > view.iso) { lo = mid; } else { hi = mid; }
  }
  return 0.5 * (lo + hi);
}

fn seaField(p: vec3f, density: f32) -> f32 {
  if (!(${on})) { return density; }
  let inward = seamInward(p.xz);
  if (inward >= ${seam.toFixed(2)}) { return density; }
  // the heights blended, not the densities: two surfaces' densities mixed jump from one
  // height to the other where the weight passes the iso level -- a cliff along the seam
  let w = 1.0 - smoothstep(0.0, ${seam.toFixed(2)}, inward);
  let sea = seaHeightNow(p);
  let h = mix(fieldColumnTop(p.xz, sea), sea, w);
  return clamp(view.iso + (h - p.y) / (3.0 * view.voxel), 0.0, 1.0);
}`;
}

export const FIELD_WGSL = /* wgsl */ `
// Sampled slightly inside the walls: no particles exist beyond a wall, so the splatted
// density falls off across the last couple of voxels there, and liquid pressed against the
// glass would otherwise show that falloff as a speckled half-density surface.
fn fieldAt(p: vec3f) -> vec4f {
  let inset = vec3f(view.voxel * 2.0);
  let q = clamp(p, inset, view.domain - inset);
  let f = textureSampleLevel(field, fieldSampler, q / view.domain, 0.0);
  return vec4f(seaField(p, f.r), f.gba);
}

fn densityAt(p: vec3f) -> f32 {
  return fieldAt(p).r;
}

// Empty-space skipping over the resolve's 8x8x4-voxel blocks (occupancySource): from p, the
// distance along rd to the far side of p's block when the field is zero throughout it (and
// for a block around it), else 0.
const OCC_BLOCK = vec3f(8.0, 8.0, 4.0);
fn emptySkip(p: vec3f, rd: vec3f) -> f32 {
  let counts = (vec3i(round(view.domain / view.voxel)) + vec3i(7, 7, 3)) / vec3i(8, 8, 4);
  let b = vec3i(floor(p / (view.voxel * OCC_BLOCK)));
  if (any(b < vec3i(0)) || any(b >= counts)) { return 0.0; }
  if (occupancy[u32(b.x + counts.x * (b.y + counts.y * b.z))] != 0u) { return 0.0; }
  let lo = vec3f(b) * OCC_BLOCK * view.voxel;
  return boxHit(p, rd, lo, lo + OCC_BLOCK * view.voxel).y + view.voxel * 0.01;
}

fn boxHit(ro: vec3f, rd: vec3f, lo: vec3f, hi: vec3f) -> vec2f {
  let inv = 1.0 / rd;
  let t0 = (lo - ro) * inv;
  let t1 = (hi - ro) * inv;
  let tmin = min(t0, t1);
  let tmax = max(t0, t1);
  return vec2f(max(max(tmin.x, tmin.y), max(tmin.z, 0.0)), min(min(tmax.x, tmax.y), tmax.z));
}

// First point along the ray, before tMax, where the liquid surface is crossed (bisection-
// refined), or w = 0 if none: xyz = point, w = 1.
fn marchSurface(ro: vec3f, rd: vec3f, tMax: f32) -> vec4f {
  var box = boxHit(ro, rd, vec3f(0.0), view.domain);
  box.y = min(box.y, tMax);
  if (box.x >= box.y) { return vec4f(0.0); }
  let stepLen = view.voxel * 0.8;
  var t = box.x;
  var prevT = t;
  var hit = false;
  // The break at the box exit ends the march; the bound only caps a runaway loop (a 4 m
  // box diagonal at 200 cells/m is ~2000 steps).
  // Only a sample that read nothing at all looks for an empty block to skip.
  var empty = true;
  for (var i = 0; i < 4096; i = i + 1) {
    if (t > box.y) { break; }
    if (empty) {
      let skip = emptySkip(ro + rd * t, rd);
      if (skip > 0.0) {
        t = t + skip;
        prevT = t;
        continue;
      }
    }
    let density = densityAt(ro + rd * t);
    empty = density == 0.0;
    if (density >= view.iso) { hit = true; break; }
    prevT = t;
    t = t + stepLen;
  }
  if (!hit) { return vec4f(0.0); }
  var a = prevT;
  var b = t;
  for (var j = 0; j < 6; j = j + 1) {
    let m = 0.5 * (a + b);
    if (densityAt(ro + rd * m) >= view.iso) { b = m; } else { a = m; }
  }
  return vec4f(ro + rd * b, 1.0);
}
`;

/** Light meeting the liquid, shared by the raymarcher and the sun pass (sunlight.ts): normals
 * from the field, Fresnel, and the liquid's absorption. Needs FIELD_WGSL. */
export const OPTICS_WGSL = /* wgsl */ `
const WATER_IOR: f32 = 1.333;

// Shading gradient: central differences 2 voxels apart. Normals at the field's own scale (1)
// ripple with the particles; 3 apart smoothed the surface's real detail away too (water read
// as overly smooth). The highlight compares this normal with a 6-voxel one (sunHighlight).
fn gradient(p: vec3f) -> vec3f {
  let e = view.voxel * 2.0;
  return vec3f(
    densityAt(p + vec3f(e, 0.0, 0.0)) - densityAt(p - vec3f(e, 0.0, 0.0)),
    densityAt(p + vec3f(0.0, e, 0.0)) - densityAt(p - vec3f(0.0, e, 0.0)),
    densityAt(p + vec3f(0.0, 0.0, e)) - densityAt(p - vec3f(0.0, 0.0, e)),
  );
}

// Liquid normal (pointing out of the liquid) at a surface point.
fn surfaceNormal(p: vec3f) -> vec3f {
  let g = -gradient(p);
  return select(vec3f(0.0, 1.0, 0.0), normalize(g), dot(g, g) > 1e-12);
}

// Unpolarized Fresnel reflectance for light going from index n1 into n2, eta = n1 / n2;
// 1 on total internal reflection.
fn fresnel(cosI: f32, eta: f32) -> f32 {
  let sinT2 = eta * eta * (1.0 - cosI * cosI);
  if (sinT2 >= 1.0) { return 1.0; }
  let cosT = sqrt(1.0 - sinT2);
  let rs = (eta * cosI - cosT) / (eta * cosI + cosT);
  let rp = (cosI - eta * cosT) / (cosI + eta * cosT);
  return 0.5 * (rs * rs + rp * rp);
}

// Outward normal of the tank face a ray enters through: the slab whose near plane is hit last.
fn boxEntryNormal(ro: vec3f, rd: vec3f) -> vec3f {
  let inv = 1.0 / rd;
  let tNear = min(-ro * inv, (view.domain - ro) * inv);
  if (tNear.x >= tNear.y && tNear.x >= tNear.z) { return vec3f(-sign(rd.x), 0.0, 0.0); }
  if (tNear.y >= tNear.z) { return vec3f(0.0, -sign(rd.y), 0.0); }
  return vec3f(0.0, 0.0, -sign(rd.z));
}

// Outward normal of the tank face a ray inside it leaves through: the slab whose far plane is
// hit first.
fn boxExitNormal(ro: vec3f, rd: vec3f) -> vec3f {
  let inv = 1.0 / rd;
  let tFar = max(-ro * inv, (view.domain - ro) * inv);
  if (tFar.x <= tFar.y && tFar.x <= tFar.z) { return vec3f(sign(rd.x), 0.0, 0.0); }
  if (tFar.y <= tFar.z) { return vec3f(0.0, sign(rd.y), 0.0); }
  return vec3f(0.0, 0.0, sign(rd.z));
}
`;

export function pickSource(): string {
  return /* wgsl */ `
${PICK.wgsl("Pick")}
@group(0) @binding(0) var<uniform> view: Pick;
@group(0) @binding(1) var field: texture_3d<f32>;
@group(0) @binding(2) var fieldSampler: sampler;
@group(0) @binding(3) var<storage, read_write> result: array<vec4f>;
@group(0) @binding(4) var<storage, read> occupancy: array<u32>;
fn seaField(p: vec3f, density: f32) -> f32 { return density; }
${FIELD_WGSL}

// w = 1: liquid surface hit; w = 2: the tank floor (no liquid in the way); w = 0: nothing.
@compute @workgroup_size(1)
fn main() {
  let hit = marchSurface(view.origin, view.direction, 1e30);
  if (hit.w > 0.0) {
    result[0] = hit;
    return;
  }
  if (view.direction.y < 0.0) {
    let p = view.origin + view.direction * (-view.origin.y / view.direction.y);
    if (all(p.xz >= vec2f(0.0)) && all(p.xz <= view.domain.xz)) {
      result[0] = vec4f(p, 2.0);
      return;
    }
  }
  result[0] = vec4f(0.0);
}
`;
}

// One particle's splat: `fn splatParticle(id)` calls `fn splatAdd(v: vec3i, value: u32)`
// (defined by the kernel) for each render voxel v within its ellipsoid (anisotropy.ts: the
// particle's smoothed centre and shape), with the poly6 weight in fixed point (rp.scale).
// Integer sums: the same in any order.
const SPLAT_PARTICLE_WGSL = /* wgsl */ `
// The liquid share of the particle being splatted (1 less its spray share, anisotropy.ts sprayBelow)
var<private> splatLiquid: f32 = 1.0;
// One ellipsoid, centred at c (world), with shape A (diagA, 2 x offA) and half-size reach (voxels).
fn splatEllipsoid(c: vec3f, diagA: vec3f, offA: vec3f, reach: vec3f) {
  let g = c / rp.voxel - vec3f(0.5);
  let lo = max(vec3i(ceil(g - reach)), slabLo());
  let hi = min(vec3i(floor(g + reach)), slabHi());
  let inv = 1.0 / rp.radius;
  for (var z = lo.z; z <= hi.z; z = z + 1) {
    for (var y = lo.y; y <= hi.y; y = y + 1) {
      for (var x = lo.x; x <= hi.x; x = x + 1) {
        let d = (vec3f(f32(x), f32(y), f32(z)) - g) * inv;
        let s = 1.0 - dot(diagA, d * d) - dot(offA, vec3f(d.x * d.y, d.x * d.z, d.y * d.z));
        if (s <= 0.0) { continue; }
        splatAdd(vec3i(x, y, z), u32(s * s * s * rp.scale * splatLiquid));
      }
    }
  }
}

fn splatParticle(id: u32) {
  let s0 = shapes[2u * id];
  let centre = bitcast<vec3f>(s0.xyz);
  if (centre.x < 0.0) { return; } // dead (narrow band, drains)
  let s1 = shapes[2u * id + 1u];
  // (anisotropy.ts): A.xx, A.yy | A.zz, A.xy | A.xz, A.yz | extent.xy | extent.z.
  let a0 = unpack2x16float(s0.w);
  let a1 = unpack2x16float(s1.x);
  let a2 = unpack2x16float(s1.y);
  // d^T A d = diagA . d^2 + offA . (d.x d.y, d.x d.z, d.y d.z).
  let diagA = vec3f(a0, a1.x);
  let offA = vec3f(a1.y, a2) * 2.0;
  let last = unpack2x16float(s1.w);
  let reach = rp.radius * vec3f(unpack2x16float(s1.z), last.x);
  // torn water drawn as spray (anisotropy.ts sprayBelow): its share goes to the path tracer's spray
  splatLiquid = 1.0 - last.y;
  if (splatLiquid <= 0.0) { return; }
  splatEllipsoid(centre, diagA, offA, reach);
  // Near a solid, a ghost: the particle mirrored across the solid's surface. No particles lie
  // inside a solid, so without it the density would fall away towards the surface and leave
  // a skin of air between the liquid and every wall, step and pillar it touches.
  let gap = sceneSdf(centre);
  if (gap < max(reach.x, max(reach.y, reach.z)) * rp.voxel) {
    splatEllipsoid(centre - 2.0 * max(gap, 0.0) * solidNormal(centre), diagA, offA, reach);
  }
  // Past an open side of the tank the water goes on (along the street, out to sea), and past
  // the seaward wall of a scene with a sea it is drawn going on, but no particles lie beyond
  // either, so the density thinned towards the side and the surface sagged into it -- two
  // voxels over the last six, enough to bend light through it into a dark band on the bed. A
  // ghost mirrored across the side carries the water through.
  if (MIRROR_SIDES != 0u) {
    let near = max(reach.x, max(reach.y, reach.z)) * rp.voxel;
    for (var a = 0u; a < 3u; a = a + 2u) {
      // Mirroring along x flips the shape's xy and xz terms; along z, xz and yz.
      let flip = select(vec3f(1.0, -1.0, -1.0), vec3f(-1.0, -1.0, 1.0), a == 0u);
      if ((MIRROR_SIDES & (1u << a)) != 0u && centre[a] >= 0.0 && centre[a] < near) {
        var ghost = centre;
        ghost[a] = -centre[a];
        splatEllipsoid(ghost, diagA, offA * flip, reach);
      }
      let beyond = params.domain[a] - centre[a];
      if ((MIRROR_SIDES & (8u << a)) != 0u && beyond >= 0.0 && beyond < near) {
        var ghost = centre;
        ghost[a] = params.domain[a] + beyond;
        splatEllipsoid(ghost, diagA, offA * flip, reach);
      }
    }
  }
}
fn voxelIndex(v: vec3i) -> u32 { return slabIndex(v); }`;

const SPLAT_BINDINGS = (cfg: ShaderConfig) => `${prelude(cfg)}
// Sides the water carries on past (splatParticle): the open ones, and the walls with the open
// sea beyond (sea.ts seaSides).
const MIRROR_SIDES: u32 = OPEN_SIDES | ${cfg.seaSides ?? 0}u;
${RENDER_PARAMS.wgsl("RenderParams")}
@group(0) @binding(1) var<uniform> rp: RenderParams;
@group(0) @binding(2) var<storage, read> shapes: array<vec4u>;
@group(0) @binding(3) var<storage, read_write> density: array<atomic<u32>>;
${SLAB_WGSL}
${SPLAT_PARTICLE_WGSL}`;

/** Splat with one invocation per particle, every voxel a global atomic. */
export function splatSource(cfg: ShaderConfig): string {
  return /* wgsl */ `${SPLAT_BINDINGS(cfg)}
fn splatAdd(v: vec3i, value: u32) { atomicAdd(&density[voxelIndex(v)], value); }
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let id = linearId(gid, nwg);
  if (id >= params.numParticles) { return; }
  splatParticle(id);
}
`;
}

/** Render voxels a round splat from a tile can reach along each axis, from its first voxel
 * minus floor(radius + 1/2): render factor x tile + radius + floor(radius + 1/2) (see
 * tiledSplatSource). */
export function splatRegion(renderFactor: number, radius: number): { low: number; size: [number, number, number] } {
  const low = Math.floor(radius + 0.5);
  return { low, size: PARTICLE_TILE.map((t) => renderFactor * t + Math.floor(radius) + low) as [number, number, number] };
}
const SPLAT_WG = 256;

/**
 * Splat over the solver's ParticleTiles: one workgroup per tile sums its particles' splats
 * into workgroup memory covering every voxel they can reach, then adds each nonzero voxel
 * to `density` once -- the tiled P2G scheme (p2g.ts) for the render field. A particle in
 * cell c has g in [F c - 1/2, F (c + 1) - 1/2) render voxels (F = render factor), so a round
 * splat spans F c - floor(R + 1/2) .. F (c + 1) + R - 1; a stretched one, or one moved by
 * un-jittering and smoothing, can reach past that, and such voxels go straight to `density`.
 */
export function tiledSplatSource(cfg: ShaderConfig, numTiles: number, renderFactor: number, radius: number): string {
  const { low, size } = splatRegion(renderFactor, radius);
  const voxels = size[0] * size[1] * size[2];
  return /* wgsl */ `${SPLAT_BINDINGS(cfg)}
${TILE_WGSL}
${tileListWgsl(4, numTiles)}
const REGION = vec3i(${size.join(", ")});
var<workgroup> sums: array<atomic<u32>, ${voxels}>;
fn regionLow() -> vec3i { return tileOrigin * ${renderFactor} - vec3i(${low}); }
fn splatAdd(v: vec3i, value: u32) {
  let l = v - regionLow();
  if (all(l >= vec3i(0)) && all(l < REGION)) {
    atomicAdd(&sums[u32(l.x + REGION.x * (l.y + REGION.y * l.z))], value);
  } else {
    atomicAdd(&density[voxelIndex(v)], value);
  }
}
@compute @workgroup_size(${SPLAT_WG})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {
  let count = tileWorkgroupBegin(wid.x + wid.y * nwg.x, li);
  if (count == 0u) { return; }
  for (var i = li; i < ${voxels}u; i = i + ${SPLAT_WG}u) { atomicStore(&sums[i], 0u); }
  workgroupBarrier();
  for (var k = li; k < count; k = k + ${SPLAT_WG}u) { splatParticle(tileParticle(k)); }
  workgroupBarrier();
  for (var i = li; i < ${voxels}u; i = i + ${SPLAT_WG}u) {
    let value = atomicLoad(&sums[i]);
    if (value == 0u) { continue; }
    let j = i32(i);
    let v = regionLow() + vec3i(j % REGION.x, (j / REGION.x) % REGION.y, j / (REGION.x * REGION.y));
    if (inSlab(v)) { atomicAdd(&density[voxelIndex(v)], value); }
  }
}
`;
}

/** Narrow band: render voxels inside the grid-carried virtual region get bulk-liquid density
 * `full` (fixed point) -- the particles that would have splatted there are on the grid. */
export function interiorFillSource(cfg: ShaderConfig, renderFactor: number, full: number): string {
  return /* wgsl */ `${prelude(cfg)}
${RENDER_PARAMS.wgsl("RenderParams")}
@group(0) @binding(1) var<uniform> rp: RenderParams;
@group(0) @binding(2) var<storage, read> virtualCells: array<u32>;
@group(0) @binding(3) var<storage, read_write> density: array<atomic<u32>>;
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let id = linearId(gid, nwg);
  // (over the slab's voxels: id indexes the density buffer, v is the voxel in the whole field)
  let w = rp.slab.y - rp.slab.x;
  if (id >= w * rp.dims.y * rp.dims.z) { return; }
  let v = vec3u(rp.slab.x + id % w, (id / w) % rp.dims.y, id / (w * rp.dims.y));
  if (virtualCells[cellIndex(vec3i(v / ${renderFactor}u))] != 0u) { atomicAdd(&density[id], ${full}u); }
}
`;
}

/** Fixed-point scale of the foam accumulator (one particle's full weight). */
export const FOAM_SCALE = 4096;
/** Foam splats (foamSplatSource), in render voxels and seconds. */
const FOAM_SIGMA = 0.7;
const FOAM_SIGMA_NORMAL = 0.6;
const FOAM_STREAK_TIME = 0.06;
const FOAM_MAX_STRETCH = 5;
const FOAM_REACH = 7;

/** White water (whitewater.ts) into the foam accumulator: each live particle adds its weight
 * -- fading out over its last half second, bubbles at 0.6 -- trilinearly to the 8 render
 * voxels around it. */
export function foamSplatSource(capacity: number): string {
  return /* wgsl */ `
${RENDER_PARAMS.wgsl("RenderParams")}
@group(0) @binding(0) var<uniform> rp: RenderParams;
@group(0) @binding(1) var<storage, read> positions: array<vec4f>;
@group(0) @binding(2) var<storage, read> velocities: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> foam: array<atomic<u32>>;
// This frame's liquid splat (raw, before the resolve's blur): its gradient is the surface's
// normal near a foam particle.
@group(0) @binding(4) var<storage, read> density: array<u32>;
${SLAB_WGSL}

// Foam lies in the surface and the flow draws it out: each particle is a Gaussian ellipsoid
// (in render voxels) FOAM_SIGMA across, FOAM_SIGMA_NORMAL through the surface, and along the
// flow longer by its speed over FOAM_STREAK_TIME, up to FOAM_MAX_STRETCH. (Splatted as points
// and blurred alike in every direction, foam read as round cotton-wool dabs.)
const FOAM_SIGMA: f32 = ${FOAM_SIGMA};
const FOAM_SIGMA_NORMAL: f32 = ${FOAM_SIGMA_NORMAL};
const FOAM_STREAK_TIME: f32 = ${FOAM_STREAK_TIME};
const FOAM_MAX_STRETCH: f32 = ${FOAM_MAX_STRETCH};
// Half-size of the deposit box, voxels: the ellipsoid out to 2 sigma.
const FOAM_REACH: i32 = ${FOAM_REACH};

fn rawAt(c: vec3i) -> f32 { return f32(density[slabIndex(clamp(c, slabLo(), slabHi()))]); }

@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let id = gid.x + gid.y * nwg.x * ${WG}u;
  if (id >= ${capacity}u) { return; }
  let pos4 = positions[id];
  if (pos4.w <= 0.0) { return; }
  // Spray is drawn as spray (sprites or the neural spray), not into the field: white water counts here by how much it
  // isn't in the air (whitewater.ts AIR_SCALE), so a particle crossing the surface fades between the two.
  let vel4 = velocities[id];
  let ground = 1.0 - fract(vel4.w) / ${AIR_SCALE.toFixed(3)};
  if (ground < 0.01) { return; }
  let weight = clamp(pos4.w / 0.5, 0.0, 1.0) * select(1.0, 0.6, vel4.w > 1.5) * ground * ${FOAM_SCALE}.0;
  let g = pos4.xyz / rp.voxel - vec3f(0.5);
  let c = vec3i(round(g));

  // The frame: n out of the liquid, t1 along the flow in the surface, t2 across it.
  let grad = vec3f(
    rawAt(c + vec3i(2, 0, 0)) - rawAt(c - vec3i(2, 0, 0)),
    rawAt(c + vec3i(0, 2, 0)) - rawAt(c - vec3i(0, 2, 0)),
    rawAt(c + vec3i(0, 0, 2)) - rawAt(c - vec3i(0, 0, 2)),
  );
  let n = select(vec3f(0.0, 1.0, 0.0), -normalize(grad), dot(grad, grad) > 1e-6);
  let along = vel4.xyz - n * dot(vel4.xyz, n);
  let speed = length(along);
  let helper = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), abs(n.x) > 0.9);
  let t1 = select(normalize(cross(n, helper)), along / max(speed, 1e-6), speed > 1e-4);
  let t2 = cross(n, t1);
  let stretch = clamp(1.0 + speed * FOAM_STREAK_TIME / (FOAM_SIGMA * rp.voxel), 1.0, FOAM_MAX_STRETCH);
  let inv = vec3f(1.0 / (FOAM_SIGMA * stretch), 1.0 / FOAM_SIGMA, 1.0 / FOAM_SIGMA_NORMAL);
  // The box: the 2-sigma ellipsoid's extent along each grid axis.
  let s1 = t1 * FOAM_SIGMA * stretch;
  let s2 = t2 * FOAM_SIGMA;
  let sn = n * FOAM_SIGMA_NORMAL;
  let reach = min(vec3i(ceil(2.0 * sqrt(s1 * s1 + s2 * s2 + sn * sn))), vec3i(FOAM_REACH));

  // Normalized by the Gaussian's integral within 2 sigma ((2 pi)^1.5 sigma^3 x 0.7385): at
  // these widths the voxel sum matches it to ~1%. Only voxels inside the 2-sigma ellipsoid get
  // an atomic (~60 at full stretch, of a box of up to ~1000).
  let scale = weight / (15.7496 * 0.7385 / (inv.x * inv.y * inv.z));
  for (var z = -reach.z; z <= reach.z; z = z + 1) {
    for (var y = -reach.y; y <= reach.y; y = y + 1) {
      for (var x = -reach.x; x <= reach.x; x = x + 1) {
        let v = c + vec3i(x, y, z);
        let d = vec3f(v) - g;
        let q = vec3f(dot(d, t1), dot(d, t2), dot(d, n)) * inv;
        let q2 = dot(q, q);
        if (q2 > 4.0 || !inSlab(v)) { continue; }
        let w = u32(scale * exp(-0.5 * q2) + 0.5);
        if (w > 0u) { atomicAdd(&foam[slabIndex(v)], w); }
      }
    }
  }
}
`;
}

/** The flow at each cell centre (the mean of its faces' velocities) into a small filterable
 * texture, for the raymarch: the surface foam's lace pattern moves with it (foamLace). */
export function flowSource(cfg: ShaderConfig): string {
  return /* wgsl */ `${prelude(cfg)}
@group(0) @binding(1) var<storage, read> gridVel: array<f32>;
@group(0) @binding(2) var flow: texture_storage_3d<rgba16float, write>;
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec3i(gid);
  if (!cellInRange(c)) { return; }
  var v = vec3f(0.0);
  for (var axis = 0u; axis < 3u; axis = axis + 1u) {
    var e = vec3i(0);
    e[axis] = 1;
    v[axis] = 0.5 * (gridVel[faceIndex(axis, c)] + gridVel[faceIndex(axis, c + e)]);
  }
  textureStore(flow, c, vec4f(v, 0.0));
}
`;
}

/** The render field's texel format: two half floats (r = surface, g = foam) where the device
 * can write rg16float from a shader ("texture-formats-tier1"), else rgba16float with b and a
 * unused -- twice the memory, and the field is the renderer's largest allocation (8 voxels
 * per simulation cell). Both are filterable. */
export type FieldFormat = "rg16float" | "rgba16float";

export function fieldFormat(device: GPUDevice): FieldFormat {
  return device.features.has("texture-formats-tier1") ? "rg16float" : "rgba16float";
}

export function fieldTexelBytes(format: FieldFormat): number {
  return format === "rg16float" ? 4 : 8;
}

/** The splatted density, normalized so bulk liquid reads ~1, into a filterable half-float 3D
 * texture for the raymarcher (see FieldFormat): r = a 5x5x5 binomial blur (the surface), g =
 * foam. With round splats a blur that wide rounded off thin sheets and droplets, and a 3x3x3
 * one left the particles' bumps -- water like crumpled cellophane; the anisotropic splats
 * (anisotropy.ts) pack a sheet's mass into its plane, so it survives the wider blur. */
export function resolveSource(foam: boolean, format: FieldFormat = "rgba16float"): string {
  return /* wgsl */ `
${RENDER_PARAMS.wgsl("RenderParams")}
@group(0) @binding(0) var<uniform> rp: RenderParams;
@group(0) @binding(1) var<storage, read> density: array<u32>;
@group(0) @binding(2) var field: texture_storage_3d<${format}, write>;
// Per 8x8x4 block (one workgroup): 1 if any density within it or its 2-voxel apron.
@group(0) @binding(3) var<storage, read_write> blocks: array<u32>;
${foam ? "@group(0) @binding(4) var<storage, read> foam: array<u32>;" : ""}
${SLAB_WGSL}

// One workgroup blurs an 8x8x4 block of voxels from a shared 12x12x8 tile (the block plus
// the 5^3 blur's 2-voxel apron): ~5 global reads per voxel instead of 125, and a block whose
// whole tile is empty (most of a tank is air) skips the blur entirely.
const BLOCK = vec3i(8, 8, 4);
const TILE = vec3i(12, 12, 8);
const TILE_SIZE: u32 = 1152u;
var<workgroup> tile: array<f32, TILE_SIZE>;
var<workgroup> occupied: atomic<u32>;

// (clamped to the slab's voxels: the field's own edges, and a slab's edges, which lie at least the
// blur's apron beyond the voxels it resolves -- renderer.ts SLAB_APRON)
fn voxelOf(c: vec3i) -> u32 { return slabIndex(clamp(c, slabLo(), slabHi())); }
fn at(c: vec3i) -> f32 { return f32(density[voxelOf(c)]); }
${
  foam
    ? `// White water: the foam accumulator (already shaped, foamSplatSource) into b. A block holding foam but
// no liquid (spray in the air) is busy too.
var<workgroup> foamTile: array<f32, TILE_SIZE>;
fn foamAt(c: vec3i) -> f32 { return f32(foam[voxelOf(c)]); }`
    : ""
}

fn tileAt(t: vec3i) -> f32 {
  return tile[u32(t.x + TILE.x * (t.y + TILE.y * t.z))];
}

@compute @workgroup_size(8, 8, 4)
fn main(@builtin(local_invocation_id) lid: vec3u, @builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid0: vec3u) {
  // The block in the whole field (the dispatch covers the slab's block columns, from rp.slab.z).
  let wid = wid0 + vec3u(rp.slab.z, 0u, 0u);
  let nwg = (rp.dims + vec3u(7u, 7u, 3u)) / vec3u(BLOCK);
  let gid = wid * vec3u(BLOCK) + lid;
  let origin = vec3i(wid) * BLOCK - vec3i(2);
  var nonzero = 0u;
  for (var i = li; i < TILE_SIZE; i = i + 256u) {
    let t = vec3i(i32(i % 12u), i32((i / 12u) % 12u), i32(i / 144u));
    let v = at(origin + t);
    tile[i] = v;
    nonzero = nonzero | u32(v > 0.0);
${
  foam
    ? `    let f = foamAt(origin + t);
    foamTile[i] = f;
    nonzero = nonzero | u32(f > 0.0);`
    : ""
}
  }
  if (nonzero != 0u) { atomicOr(&occupied, 1u); }
  workgroupBarrier();
  let busy = atomicLoad(&occupied) != 0u;
  if (li == 0u) { blocks[wid.x + nwg.x * (wid.y + nwg.y * wid.z)] = u32(busy); }
  if (any(gid >= rp.dims)) { return; }
  let c = vec3i(gid);
  if (!busy) {
    textureStore(field, c, vec4f(0.0, 0.0, 0.0, 1.0));
    return;
  }
  let t0 = c - origin - vec3i(2);
  // 1-4-6-4-1 binomial weights.
  let wide = array<f32, 5>(1.0, 4.0, 6.0, 4.0, 1.0);
  var sumWide = 0.0;
  var sumFoam = 0.0;
  for (var z = 0; z < 5; z = z + 1) {
    for (var y = 0; y < 5; y = y + 1) {
      for (var x = 0; x < 5; x = x + 1) {
        let q = t0 + vec3i(x, y, z);
        let v = tileAt(q);
        sumWide = sumWide + wide[x] * wide[y] * wide[z] * v;
      }
    }
  }
  let k = rp.invFullDensity / rp.scale;
  // Foam unblurred: its splats are already shaped (foamSplatSource).
${foam ? "  sumFoam = foamTile[u32(t0.x + 2 + TILE.x * (t0.y + 2 + TILE.y * (t0.z + 2)))];" : ""}
  textureStore(field, c, vec4f(sumWide / 4096.0 * k, sumFoam * rp.foamNorm, 0.0, 1.0));
}
`;
}

/** A column of the field the sea edge is measured in: render-voxel x and z, and the height
 * (m) of the solid floor under it, from the scene's distance field. */
export interface SeaEdgeColumn {
  x: number;
  z: number;
  floor: number;
}

/**
 * How far the simulated water at the tank's seaward edge stands above the analytic swell there,
 * once a frame, into seaEdge[0]: the open sea's surface is raised or lowered by it to meet the
 * simulated water across the seam (seaHeight). Low-passed (`edge.y`, a quarter of a second
 * here): the edge's density field has one-frame holes as the trough passes (the narrow
 * band's grid-carried water turning back into particles), 20-25 mm dips that, followed frame
 * by frame, still jumped the whole open sea once a cycle. Only the slow mismatch matters.
 *
 * Each column's height is its floor plus the integral of smoothstep(0.25, 0.75, density) up
 * from it. For a blurred surface the integral lands where the density crosses 1/2 -- the iso
 * level the raymarch draws -- while a droplet above the surface adds only its own small volume,
 * so the level moves smoothly. (A search down the column for the crossing did not: once a
 * wave period the swell breaks against the tank's seaward wall, the search caught the spray,
 * and the whole open sea jumped -- a flicker every cycle.) Above the floor only: the
 * renderer's ghost splats put density inside the solid.
 */
export function seaEdgeSource(columns: readonly SeaEdgeColumn[], dimsY: number, voxel: number, ocean: Ocean | null, level: number): string {
  const n = columns.length;
  return /* wgsl */ `
@group(0) @binding(0) var field: texture_3d<f32>;
@group(0) @binding(1) var<storage, read_write> seaEdge: array<f32>;
// x: the simulated time; y: the low-pass weight this frame; zw: the tank's place in the sea.
@group(0) @binding(2) var<uniform> edge: vec4f;
${swellWgsl(ocean, "edge.zw")}
var<private> COLUMNS: array<vec3f, ${n}> = array<vec3f, ${n}>(${columns.map((c) => `vec3f(${c.x}.0, ${c.z}.0, ${c.floor.toFixed(5)})`).join(", ")});
const VOXEL: f32 = ${voxel.toFixed(8)};
var<workgroup> sums: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) li: u32) {
  var acc = 0.0;
  for (var c = 0u; c < ${n}u; c = c + 1u) {
    let col = COLUMNS[c];
    // From the first voxel wholly above the floor; the sliver below it is water (the sea edge
    // is deep), counted by starting the height there.
    let y0 = u32(max(ceil(col.z / VOXEL), 0.0));
    for (var y = y0 + li; y < ${dimsY}u; y = y + 64u) {
      acc = acc + smoothstep(0.25, 0.75, textureLoad(field, vec3i(i32(col.x), i32(y), i32(col.y)), 0).r);
    }
  }
  sums[li] = acc;
  for (var s = 32u; s > 0u; s = s >> 1u) {
    workgroupBarrier();
    if (li < s) { sums[li] = sums[li] + sums[li + s]; }
  }
  if (li == 0u) {
    var floors = 0.0;
    // The open sea's surface over the same columns (the swell comes in at angles: it differs
    // across the edge).
    var open = 0.0;
    for (var c = 0u; c < ${n}u; c = c + 1u) {
      floors = floors + max(ceil(COLUMNS[c].z / VOXEL), 0.0) * VOXEL;
      open = open + swellHeight((COLUMNS[c].xy + vec2f(0.5)) * VOXEL, edge.x);
    }
    // Voxel y spans [y, y + 1) voxels: each column is its first counted voxel's bottom plus the sum.
    let level = (floors + sums[0] * VOXEL) / ${n}.0;
    let expected = ${level.toFixed(5)} + swellRamp(edge.x) * open / ${n}.0;
    seaEdge[0] = mix(seaEdge[0], level - expected, edge.y);
  }
}
`;
}

/** The resolve's block flags dilated by one block: a block reads empty only when it and its 26
 * neighbours hold no density, so the blurred, trilinearly sampled field is exactly zero
 * anywhere in it and a march may jump across it (FIELD_WGSL emptySkip). */
export function occupancySource(): string {
  return /* wgsl */ `
${RENDER_PARAMS.wgsl("RenderParams")}
@group(0) @binding(0) var<uniform> rp: RenderParams;
@group(0) @binding(1) var<storage, read> blocks: array<u32>;
@group(0) @binding(2) var<storage, read_write> occupancy: array<u32>;
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let counts = (vec3i(rp.dims) + vec3i(7, 7, 3)) / vec3i(8, 8, 4);
  let id = i32(gid.x + gid.y * nwg.x * ${WG}u);
  if (id >= counts.x * counts.y * counts.z) { return; }
  let b = vec3i(id % counts.x, (id / counts.x) % counts.y, id / (counts.x * counts.y));
  var found = 0u;
  for (var z = -1; z <= 1; z = z + 1) {
    for (var y = -1; y <= 1; y = y + 1) {
      for (var x = -1; x <= 1; x = x + 1) {
        let q = b + vec3i(x, y, z);
        if (all(q >= vec3i(0)) && all(q < counts)) { found = found | blocks[u32(q.x + counts.x * (q.y + counts.y * q.z))]; }
      }
    }
  }
  occupancy[id] = found;
}
`;
}

/** The scene's solids (solids.ts) for the renderer and the sun pass: the field and materials,
 * or none, and tracing, normals, contact shadows and occlusion over them. Needs boxHit. */
export function solidTraceWgsl(solids: SolidField | null): string {
  // No solids: stubs, so a scene without them compiles to the shader it was before.
  if (!solids) {
    return /* wgsl */ `
struct SolidMaterial { pattern: u32, a: vec3f, b: vec3f };
fn sceneSdf(p: vec3f) -> f32 { return 1e9; }
fn visibleSdf(p: vec3f) -> f32 { return 1e9; }
fn traceSolid(ro: vec3f, rd: vec3f, tMax: f32) -> f32 { return -1.0; }
fn solidShadow(p: vec3f, l: vec3f) -> f32 { return 1.0; }
fn solidOcclusion(p: vec3f, n: vec3f) -> f32 { return 1.0; }`;
  }
  return /* wgsl */ `
struct SolidMaterial { pattern: u32, a: vec3f, b: vec3f };
${solids.wgsl}
${solids.renderWgsl}

// Distance along the ray (up to tMax) to the first solid surface, or -1: sphere tracing,
// within the solids' bounds.
fn traceSolid(ro: vec3f, rd: vec3f, tMax: f32) -> f32 {
  let b = boxHit(ro, rd, SOLID_LO - vec3f(0.01), SOLID_HI + vec3f(0.01));
  if (b.x > b.y) { return -1.0; }
  let end = min(b.y, tMax);
  var t = b.x;
  for (var i = 0; i < 160; i = i + 1) {
    if (t > end) { break; }
    let d = visibleSdf(ro + rd * t);
    if (d < 2e-4 + 2e-4 * t) { return t; }
    t = t + d;
  }
  return -1.0;
}

fn solidGradient(p: vec3f) -> vec3f {
  let e = vec2f(1.0, -1.0) * 5e-4;
  let g = e.xyy * visibleSdf(p + e.xyy) + e.yyx * visibleSdf(p + e.yyx) + e.yxy * visibleSdf(p + e.yxy) + e.xxx * visibleSdf(p + e.xxx);
  return select(vec3f(0.0, 1.0, 0.0), normalize(g), dot(g, g) > 1e-20);
}

// Soft shadow from the solids towards direction l (Quilez's penumbra estimate): 1 lit, 0 dark.
fn solidShadow(p: vec3f, l: vec3f) -> f32 {
  let b = boxHit(p, l, SOLID_LO - vec3f(0.01), SOLID_HI + vec3f(0.01));
  if (b.x > b.y) { return 1.0; }
  var lit = 1.0;
  var t = max(b.x, 0.004);
  for (var i = 0; i < 64; i = i + 1) {
    if (t > b.y) { break; }
    let d = visibleSdf(p + l * t);
    lit = min(lit, 12.0 * d / t);
    if (lit < 0.01) { return 0.0; }
    t = t + clamp(d, 0.004, 0.2);
  }
  return smoothstep(0.0, 1.0, lit);
}

// Ambient occlusion near solids (a few steps out along n): darkens corners and contact lines.
fn solidOcclusion(p: vec3f, n: vec3f) -> f32 {
  if (visibleSdf(p) > 0.6) { return 1.0; }
  var occluded = 0.0;
  var w = 1.0;
  for (var i = 1; i <= 5; i = i + 1) {
    let h = 0.03 * f32(i * i);
    occluded = occluded + w * max(h - visibleSdf(p + n * h), 0.0) / h;
    w = w * 0.6;
  }
  return clamp(1.0 - 0.45 * occluded, 0.0, 1.0);
}`;
}

/** solidTraceWgsl plus the solids' looks: material patterns and shading. */
function solidRenderWgsl(solids: SolidField | null): string {
  if (!solids) return `${solidTraceWgsl(null)}
fn shadeSolid(p: vec3f, rd: vec3f, t: f32) -> vec3f { return vec3f(0.0); }
fn shadeSolidSimple(p: vec3f, rd: vec3f, t: f32) -> vec3f { return vec3f(0.0); }`;
  return /* wgsl */ `${solidTraceWgsl(solids)}

// Coordinates on a surface facing n: the plane its normal points most along.
fn surfaceUv(p: vec3f, n: vec3f) -> vec2f {
  let a = abs(n);
  if (a.y >= a.x && a.y >= a.z) { return p.xz; }
  if (a.x >= a.z) { return vec2f(p.z, p.y); }
  return p.xy;
}

// A building's front (uv: along the wall, up; at the 1:20 of the flooded street): storeys
// FACADE_STOREY tall with a row of windows each, over a ground floor of wider shopfronts, and a
// band of trim between. Walls in a (weathered), glass in b; far off, their average.
const FACADE_STOREY = 0.15;
fn facade(uv: vec2f, a: vec3f, b: vec3f, far: f32) -> vec3f {
  let storey = floor(uv.y / FACADE_STOREY);
  let f = vec2f(uv.x / 0.11, uv.y / FACADE_STOREY - storey);
  let bay = floor(f.x);
  let fx = f.x - bay;
  var wall = a * (0.88 + 0.2 * fbm(uv * vec2f(6.0, 3.0))) * (0.94 + 0.12 * hash2(vec2f(storey, 3.0)));
  // Grime gathers low down.
  wall = wall * mix(0.8, 1.0, smoothstep(0.0, 0.3, uv.y));
  let soft = 0.02 + far * 0.2;
  var window = 0.0;
  if (storey < 0.5) {
    // Shopfronts: wide panes from just above the pavement.
    window = smoothstep(0.08, 0.08 + soft, min(fx, 1.0 - fx)) * smoothstep(0.12, 0.12 + soft, f.y) * smoothstep(0.2, 0.2 + soft, 1.0 - f.y);
  } else {
    window = smoothstep(0.28, 0.28 + soft, min(fx, 1.0 - fx)) * smoothstep(0.25, 0.25 + soft, f.y) * smoothstep(0.2, 0.2 + soft, 1.0 - f.y);
  }
  // Some windows lit a little from inside, some with blinds down.
  let pane = b + vec3f(0.06, 0.05, 0.03) * step(0.8, hash2(vec2f(bay, storey) + vec2f(11.0, 5.0)));
  let trim = (1.0 - smoothstep(0.0, 0.04 + soft, f.y)) * 0.25;
  let near = mix(wall * (1.0 - trim), pane, window);
  return mix(near, mix(wall, b, 0.3), far);
}

// A steep slope at 1:50 (uv on it, p for its height): dark earth mottled at about 10 m and 2 m real, grey rock
// outcrops in strata a metre or two apart, scree streaks running down the fall line, and tufts of the
// pasture (a) and scrub (b) on it; the grain fades far off. (It was one pale rock grey: a flat wall in frame.)
fn steepGround(p: vec3f, uv: vec2f, a: vec3f, b: vec3f, far: f32) -> vec3f {
  let big = fbm(uv * 5.0 + vec2f(7.0, 1.0));
  let mid = fbm(uv * 22.0 + vec2f(2.0, 9.0));
  var c = mix(vec3f(0.085, 0.07, 0.055), vec3f(0.17, 0.15, 0.12), clamp(big * 0.8 + mid * 0.5 - 0.15, 0.0, 1.0));
  // outcrops: layered grey rock where the big mottle runs high
  let strata = 0.5 + 0.5 * sin(p.y * 160.0 + fbm(uv * 6.0) * 7.0);
  let rock = mix(vec3f(0.12, 0.115, 0.105), vec3f(0.21, 0.2, 0.185), clamp(strata * 0.35 + mid * 0.6, 0.0, 1.0));
  c = mix(c, rock, smoothstep(0.55, 0.68, fbm(uv * 3.0 + vec2f(31.0, 4.0))));
  // scree: fine streaks down the fall line, lighter and darker
  let scree = valueNoise(vec2f(uv.x * 90.0, uv.y * 9.0) + vec2f(0.0, fbm(uv * 8.0) * 3.0));
  c = c * (0.85 + 0.3 * scree * (1.0 - 0.6 * far));
  // tufts of grass and scrub holding on
  let tuft = smoothstep(0.55, 0.7, fbm(uv * 40.0 + vec2f(13.0, 3.0)) + 0.3 * (big - 0.5));
  c = mix(c, mix(a * 0.8, b, valueNoise(uv * 70.0)), tuft * 0.85);
  // and bushes: dark scrub in clumps a few metres across
  c = mix(c, b * (0.7 + 0.5 * valueNoise(uv * 120.0)), smoothstep(0.62, 0.7, fbm(uv * 11.0 + vec2f(3.0, 17.0))));
  return c * (1.0 + (valueNoise(uv * 260.0) - 0.5) * 0.25 * (1.0 - far));
}

// A steep slope's relief (the meadow's): the shading normal tipped by the gradient of a height of noise in uv,
// k its strength (the surface itself stays smooth: the solid's SDF has none of it)
fn steepBump(p: vec3f, n: vec3f, k: f32) -> vec3f {
  let steep = 1.0 - smoothstep(0.55, 0.8, n.y);
  if (steep <= 0.0 || k <= 0.0) { return n; }
  let e = 0.004;
  let h0 = steepHeight(surfaceUv(p, n), p);
  let g = vec3f(
    steepHeight(surfaceUv(p + vec3f(e, 0.0, 0.0), n), p + vec3f(e, 0.0, 0.0)) - h0,
    steepHeight(surfaceUv(p + vec3f(0.0, e, 0.0), n), p + vec3f(0.0, e, 0.0)) - h0,
    steepHeight(surfaceUv(p + vec3f(0.0, 0.0, e), n), p + vec3f(0.0, 0.0, e)) - h0) / e;
  let gt = g - n * dot(g, n);
  return normalize(n - gt * k * steep);
}
fn steepHeight(uv: vec2f, p: vec3f) -> f32 {
  // gullies down the fall line, lumps and the strata's ledges (m at 1:50)
  let gully = fbm(vec2f(uv.x * 14.0, uv.y * 2.0)) * 0.012;
  let lumps = fbm(uv * 18.0) * 0.006 + valueNoise(uv * 70.0) * 0.0015;
  let ledge = smoothstep(0.6, 0.9, 0.5 + 0.5 * sin(p.y * 160.0 + fbm(uv * 6.0) * 7.0)) * 0.002;
  return gully + lumps + ledge;
}

fn solidAlbedo(m: SolidMaterial, p: vec3f, n: vec3f, t: f32) -> vec3f {
  let uv = surfaceUv(p, n);
  let far = smoothstep(3.0, 14.0, t);
  switch (m.pattern) {
    case 1u: { // concrete: blotchy, a fine grain
      let c = mix(m.a, m.b, fbm(uv * 2.5 + vec2f(n.x * 13.0, n.z * 7.0)));
      return c * (1.0 + (valueNoise(uv * 140.0) - 0.5) * 0.12 * (1.0 - far));
    }
    case 2u: { // building fronts; roofs in grey asphalt felt
      if (abs(n.y) > 0.7) { return mix(vec3f(0.3, 0.3, 0.3), vec3f(0.22, 0.22, 0.23), fbm(uv * 3.0)); }
      return facade(uv, m.a, m.b, far);
    }
    case 3u: { return sand(uv, m.a, m.b, far); }
    case 4u: { // rock: layered, cracked
      let layers = 0.5 + 0.5 * sin(p.y * 40.0 + fbm(uv * 1.7) * 6.0);
      return mix(m.b, m.a, clamp(fbm(uv * 4.0) * 0.7 + layers * 0.4, 0.0, 1.0));
    }
    case 5u: { // meadow at 1:50: pasture in a, scrub in b; mottled at 25 m, 5 m and 1 m, dry patches, rock
      let q = p.xz;
      let big = fbm(q * 0.8 + vec2f(3.1, 7.7));
      let mid = fbm(q * 4.0 + vec2f(1.3, 0.2));
      let fine = valueNoise(q * 45.0);
      var c = m.a * (0.75 + 0.45 * big) * (0.85 + 0.3 * mid);
      // dry, yellowed grass where the ground is high and exposed
      c = mix(c, vec3f(0.3, 0.27, 0.14), smoothstep(0.55, 0.8, big) * 0.6);
      // scrub and gorse: dark clumps
      c = mix(c, m.b, smoothstep(0.55, 0.7, fbm(q * 9.0 + vec2f(5.0, 2.0))) * (0.6 + 0.4 * big));
      c = c * (0.9 + 0.2 * fine * (1.0 - far));
      // the steep slopes: bare earth, rock and scrub (steepGround), the pasture's edge ragged into it
      let steep = 1.0 - smoothstep(0.55, 0.8, n.y);
      let edge = steep * smoothstep(0.3, 0.6, mid + 0.6 * steep - 0.25 * fbm(uv * 25.0));
      return mix(c, steepGround(p, uv, m.a, m.b, far), edge);
    }
    default: { return m.a; }
  }
}

// How wet a solid's surface at p (facing n) is, 0 to 1: liquid just off it in the tank, or
// the open sea over it outside -- the same either side of the tank's edge, or the sea bed
// showed as a lighter band where the open sea took over from the simulated water.
fn wetness(p: vec3f, n: vec3f) -> f32 {
  let q = p + n * view.voxel * 1.5;
  if (all(q > vec3f(0.0)) && all(q < view.domain)) { return smoothstep(0.1, 0.5, fieldAt(q).r); }
  if (view.seaOn < 0.5 || (all(p.xz >= vec2f(0.0)) && all(p.xz <= view.domain.xz))) { return 0.0; }
  return 1.0 - smoothstep(-view.voxel, view.voxel, p.y - seaHeight(p, edgeOffset()));
}

// shadeSolid without contact shadows or occlusion: for reflections and what is seen through
// the open sea, where those details are lost anyway.
fn shadeSolidSimple(p: vec3f, rd: vec3f, t: f32) -> vec3f {
  let n = solidGradient(p);
  let albedo = solidAlbedo(materialOf(sceneMaterial(p)), p, n, t) * (1.0 - 0.45 * wetness(p, n));
  return albedo * (view.ambient * (0.75 + 0.25 * n.y) + FLOOR_SUN * view.sunColor * sunAt(p, n));
}

// A solid's surface at p, seen along rd from distance t: skylight (occluded in its corners),
// the sun (through the liquid, as the sun pass found it, and shadowed by other solids), and
// darker where the liquid has wet it.
fn shadeSolid(p: vec3f, rd: vec3f, t: f32) -> vec3f {
  let n = solidGradient(p);
  let albedo = solidAlbedo(materialOf(sceneMaterial(p)), p, n, t) * (1.0 - 0.45 * wetness(p, n));
  let sky = view.ambient * solidOcclusion(p, n) * (0.75 + 0.25 * n.y);
  let sun = FLOOR_SUN * view.sunColor * sunAt(p, n) * solidShadow(p + n * 0.003, view.lightDir);
  return albedo * (sky + sun);
}`;
}

/** Without wakes (wakes.ts): a calm sea beyond the swell, and no boat. */
const NO_WAKES_WGSL = /* wgsl */ `
fn wakeAt(xz: vec2f, footprint: f32) -> vec3f { return vec3f(0.0); }
fn boatHit(ro: vec3f, rd: vec3f) -> f32 { return -1.0; }
fn boatNormal(p: vec3f) -> vec3f { return vec3f(0.0, 1.0, 0.0); }`;

/** How far the wakes may take the sea's surface from its level (m): the ray's search band. */
const WAKE_REACH = 1.5;

/** The raymarch's entry points (a full-screen triangle and the per-pixel trace), over raymarchLibrary. */
const RAYMARCH_ENTRIES = /* wgsl */ `
struct VsOut {
  @builtin(position) pos: vec4f,
  @location(0) ndc: vec2f,
};

@vertex
fn vertexMain(@builtin(vertex_index) i: u32) -> VsOut {
  // One oversized triangle covering the screen -- no vertex buffer.
  let xy = vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
  var out: VsOut;
  out.pos = vec4f(xy, 0.0, 1.0);
  out.ndc = xy;
  return out;
}

struct FragOut {
  @location(0) color: vec4f,
  // The liquid surface's depth (far plane where there is none): the spray sprites drawn
  // after this test against it.
  @builtin(frag_depth) depth: f32,
};

@fragment
fn fragmentMain(in: VsOut) -> FragOut {
  let nearP = view.invViewProj * vec4f(in.ndc, 0.0, 1.0);
  let farP = view.invViewProj * vec4f(in.ndc, 1.0, 1.0);
  let ro = view.cameraPos;
  let rd = normalize(farP.xyz / farP.w - nearP.xyz / nearP.w);

  var color = vec3f(0.0);
  var depth = 1.0;
  // How far the liquid (or a solid in front of it) is: glass beyond it is seen through the
  // liquid, or hidden by the solid, not drawn over it.
  var liquidT = 1e30;
  var traced = Traced(vec3f(0.0), vec3f(1.0), ro, rd, 0u);
  var surfaceP = vec3f(0.0);
  var surfaceN = vec3f(0.0, 1.0, 0.0);
  var solidT = traceSolid(ro, rd, 1e30);
  // The open sea in front: it hides what lies under it, as a solid does.
  let crossing = seaSurface(ro, rd, select(1e30, solidT, solidT >= 0.0));
  let seaT = seaFrom(ro, rd, select(1e30, solidT, solidT >= 0.0), crossing);
  if (seaT >= 0.0) { solidT = seaT; }
  let box = boxHit(ro, rd, vec3f(0.0), view.domain);
  if (box.x < box.y) {
    let surface = marchSurface(ro, rd, select(1e30, solidT, solidT >= 0.0));
    if (surface.w > 0.0) {
      let p = surface.xyz;
      liquidT = distance(p, ro);
      let clip = view.viewProj * vec4f(p, 1.0);
      depth = clamp(clip.z / clip.w, 0.0, 1.0);
      var n = surfaceNormal(p);
      if (distance(p, ro) <= box.x + 1e-5) {
        // Liquid pressed against the glass: the ray is already inside at the box entry, and
        // the (wall-inset) density has no gradient across the wall -- the interface there
        // is the wall itself, so use the entry face's normal.
        n = boxEntryNormal(ro, rd);
        // Unless that side opens on the sea: the open sea's surface meets the simulated
        // water there, a little below it at times, and the step between them showed as a
        // bright line of glass. It is the sea's surface.
        if (view.seaOn > 0.5 && n.y == 0.0) { n = seaNormal(p, rd, liquidT).xyz; }
      } else if (view.seaOn > 0.5 && seamInward(p.xz) < 2.0 * SEA_SEAM) {
        // Near the seam, the open sea's detail on the simulated water too (it carries the
        // swell, not waves shorter than a few cells), fading out inwards.
        let w = 1.0 - smoothstep(0.0, 2.0 * SEA_SEAM, seamInward(p.xz));
        let detail = oceanDetailSeen(p.xz, rd, liquidT);
        n = normalize(n - vec3f(detail.y, 0.0, detail.z) * (w * swellRamp(view.time)));
      }
      surfaceP = p;
      surfaceN = n;
      traced = traceInterfaces(p, rd, n);
    }
  }
  // What lies beyond: the camera ray's own (no liquid), or the traced path's exit -- one call
  // to background either way (see environment).
  var beyondO = ro;
  var beyondD = rd;
  var through = vec3f(1.0);
  var exit = 3u;
  if (liquidT < 1e30) {
    color = traced.color;
    through = traced.throughput;
    beyondO = traced.p - traced.d * select(0.0, 1e-3, traced.exit == 2u);
    beyondD = traced.d;
    exit = traced.exit;
  } else if (solidT >= 0.0) {
    liquidT = solidT;
    let clip = view.viewProj * vec4f(ro + rd * solidT, 1.0);
    depth = clamp(clip.z / clip.w, 0.0, 1.0);
  }
  if (exit != 0u) {
    var beyond = background(beyondO, beyondD, exit == 4u, select(-2.0, seaT, exit == 3u));
    // Out of the tank: through the glass (what it passes; its reflection back into the tank
    // is left out -- see environment).
    if (exit == 1u) { beyond = beyond * glassTransmit(beyondO, beyondD); }
    color = color + through * beyond;
  }
  if (liquidT < 1e30 && exit != 3u) {
    let p = surfaceP;
    let n = surfaceN;
    color = color + view.sunColor * sunHighlight(p, n, rd);
    // Foam on the surface: what lies just inside it, whitening (and hiding the sparkle).
    if (view.whitewater > 0.0) {
      let foam = fieldAt(p - n * view.voxel).g + fieldAt(p).g;
      let lacing = foamLace(p, n, foam, liquidT);
      color = mix(color, foamShade(n) * (0.82 + 0.3 * clamp(lacing.y, 0.0, 1.0)), lacing.x);
    }
    // Interaction feedback: a soft glow where the hand is (or would grab), with a brighter
    // rim so the reach of the push is visible.
    if (view.handGlow > 0.0) {
      let d = distance(p, view.hand) / view.handRadius;
      let fill = 1.0 - smoothstep(0.0, 1.0, d);
      let rim = 1.0 - smoothstep(0.0, 0.08, abs(d - 0.92));
      color = color + vec3f(0.35, 0.6, 0.75) * view.handGlow * (0.25 * fill + 0.6 * rim);
    }
  }
  // The seam: the analytic sea over the tank's first SEA_SEAM meters (see seaShare), wherever
  // the open sea itself isn't what shows (the liquid can hide its surface where they meet).
  let seaShown = seaT >= 0.0 && liquidT >= seaT;
  // (The camera ray's crossing: before seaT, or the solid it was traced to, whichever.)
  let seamT = crossing;
  if (seamT >= 0.0 && !seaShown) {
    let q = ro + rd * seamT;
    let share = seaShare(q);
    let overTank = all(q.xz >= vec2f(0.0)) && all(q.xz <= view.domain.xz);
    if (share > 0.0 && (share < 1.0 || overTank)) { color = mix(color, shadeSea(q, rd, seamT), share); }
  }
  let walls = glassWalls(ro, rd, liquidT);
  color = color * walls.transmit + walls.reflected;
  color = color + vec3f(0.85, 0.92, 1.0) * glassGlow(ro, rd) * view.glassBright;
  return FragOut(vec4f(toneMap(color * view.exposure), 1.0), depth);
}

// Filmic-ish tone map + gamma (the spray sprites use it too).
fn toneMap(color: vec3f) -> vec3f {
  let c = color / (color + vec3f(0.85)) * 1.85;
  return pow(clamp(c, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2));
}
`;

export function raymarchSource(solids: SolidField | null = null, ocean: Ocean | null = null, swellMap: SwellMapRect | null = null, seaSides = 0, abyss = false, wakes = false): string {
  return raymarchLibrary(solids, ocean, swellMap, seaSides, abyss, wakes) + RAYMARCH_ENTRIES;
}

/** Everything the raymarch shades with, without its entry points: the view, field, glass, floor light,
 * occupancy, flow and sea bindings (0-10, wakes 11-13), the field and the optics, the sky, the floor,
 * the solids, the open sea and the glass. The path tracer (pathtrace/liquid.ts) shades with it too. */
export function raymarchLibrary(solids: SolidField | null = null, ocean: Ocean | null = null, swellMap: SwellMapRect | null = null, seaSides = 0, abyss = false, wakes = false): string {
  const SOLID_RENDER_WGSL = solidRenderWgsl(solids);
  return /* wgsl */ `
${VIEW.wgsl("View")}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var field: texture_3d<f32>;
@group(0) @binding(2) var fieldSampler: sampler;
@group(0) @binding(3) var<storage, read> glass: array<vec4f>;
@group(0) @binding(4) var floorLight: texture_2d<f32>;
@group(0) @binding(5) var<storage, read> occupancy: array<u32>;
// The flow at cell centres (flowSource), for the foam's lace.
@group(0) @binding(6) var flow: texture_3d<f32>;
// The open sea's edge level (seaEdgeSource; 0 without a sea).
@group(0) @binding(7) var<storage, read> seaEdge: array<f32>;
${ocean ? `// The open sea's detail (ocean.ts OceanDetail): heights, slopes and mean square slopes, mipped.
@group(0) @binding(8) var oceanDetail: texture_2d_array<f32>;
@group(0) @binding(9) var oceanSampler: sampler;
// The swell round the tank (ocean.ts OceanSurface.swellMap).
@group(0) @binding(10) var swellMap: texture_2d<f32>;` : ""}
${wakes ? `// What has happened to the open sea (wakes.ts): its levels, and where they lie.
@group(0) @binding(11) var wakeTex: texture_2d_array<f32>;
@group(0) @binding(12) var wakeSampler: sampler;
@group(0) @binding(13) var<uniform> wakeView: array<vec4f, ${WAKE_VIEW_VEC4S}>;` : ""}
${swellWgsl(ocean, "view.seaOrigin")}
${swellMapWgsl(ocean, swellMap, "fieldSampler")}
${oceanDetailWgsl(ocean, "view.seaOrigin")}
${seaInwardWgsl(seaSides, "view.domain.xz")}
${seamInwardWgsl(ocean, seaSides, "view.domain.xz")}
// A bottomless sea (sea.ts bed): no floor under the water, only more water.
const ABYSS: bool = ${abyss};
const WAKE_REACH: f32 = ${wakes ? WAKE_REACH.toFixed(2) : "0.0"};
${wakes ? wakeWgsl() : NO_WAKES_WGSL}


${FIELD_WGSL}

${PHYSICAL_SKY_WGSL}

// The sky without the sun's disc: what reflections and refractions see. The disc is a
// near-delta (pow 900); off a moving, noisy surface it lands on one pixel one frame and the
// next pixel the next -- sparkle. The liquid's highlight is drawn as a lobe instead (see
// sunHighlight).
fn skyDome(rd: vec3f) -> vec3f {
  let up = clamp(rd.y, -1.0, 1.0);
  var col = mix(view.horizon, view.zenith, pow(max(up, 0.0), 0.6));
  if (view.skyModel > 1.5) {
    col = cloudDeck(rd, col);
  } else if (view.skyModel > 0.5) {
    // Below the horizon, the horizon's own colour fades into the haze.
    col = physicalSky(normalize(vec3f(rd.x, max(rd.y, 0.0), rd.z)));
  }
  let sun = max(dot(rd, view.lightDir), 0.0);
  // A low sun's warm haze: strongest along the horizon, towards the sun.
  col = col + view.sunColor * view.sunGlow * (pow(sun, 6.0) * 0.6 + pow(sun, 1.5) * 0.15) * exp(-max(up, 0.0) * 5.0);
  col = mix(col, view.below, smoothstep(0.0, -0.3, up));
  return col + view.sunColor * vec3f(1.0, 0.92, 0.8) * pow(sun, 12.0) * 0.18;
}

// Value noise on an integer hash (fbm's sin hash bands into blocks over the wide coordinates the
// cloud deck and the sea's foam use), and its fractal sum: five octaves, rotated between them.
fn ihash2(c: vec2i) -> f32 {
  var h = (u32(c.x) * 1597334677u) ^ (u32(c.y) * 3812015801u);
  h = (h ^ (h >> 16u)) * 2246822519u;
  h = (h ^ (h >> 13u)) * 3266489917u;
  return f32(h ^ (h >> 16u)) * (1.0 / 4294967296.0);
}
fn inoise(q: vec2f) -> f32 {
  let c = vec2i(floor(q));
  let f = q - floor(q);
  let u = f * f * (3.0 - 2.0 * f);
  return mix(mix(ihash2(c), ihash2(c + vec2i(1, 0)), u.x), mix(ihash2(c + vec2i(0, 1)), ihash2(c + vec2i(1, 1)), u.x), u.y);
}
fn ifbm(q0: vec2f) -> f32 {
  var q = q0;
  var a = 0.5;
  var s = 0.0;
  for (var i = 0; i < 5; i = i + 1) {
    s = s + a * inoise(q);
    q = vec2f(1.6 * q.x - 1.2 * q.y, 1.2 * q.x + 1.6 * q.y) + vec2f(17.3, 5.1);
    a = a * 0.5;
  }
  return s / 0.96875;
}

// The look's cloud deck over the gradient sky (looks.ts clouds; skyModel 2, skyA = cover, darkness,
// billow size): fbm where the ray meets a deck 1 km up, drifting with the time; the heavy billows
// darken the gradient, the thin parts and the gaps let more of it through (brighter towards the
// sun), and the whole deck fades into the horizon's haze.
fn cloudDeck(rd: vec3f, base: vec3f) -> vec3f {
  if (rd.y <= 0.0) { return base; }
  let q = rd.xz / max(rd.y, 0.03) * (1000.0 / view.skyA.z) + vec2f(view.time * 0.012, view.time * 0.004);
  let n = ifbm(q) * 0.7 + ifbm(q * 2.3 + vec2f(41.0, 7.0)) * 0.3;
  let cover = view.skyA.x;
  var density = smoothstep(1.0 - cover - 0.25, 1.0 - cover + 0.45, n);
  // the break round the sun (skyB = its width across, its glow), its edge ragged with the billows
  let gap = view.skyB.x;
  let toSun = acos(clamp(dot(rd, view.lightDir), -1.0, 1.0));
  let parted = select(0.0, 1.0 - smoothstep(0.3 * gap, 0.5 * gap, toSun + 0.9 * gap * (n - 0.5)), gap > 0.0);
  density = density * (1.0 - parted);
  // the heavy masses: broader than the billows, darkest where both are thick
  let belly = smoothstep(0.4, 0.75, ifbm(q * 0.45 + vec2f(3.0, 19.0))) * density;
  let sun = pow(max(dot(rd, view.lightDir), 0.0), 3.0);
  let thin = base * (1.08 + 0.6 * sun + view.skyB.y * parted * pow(max(dot(rd, view.lightDir), 0.0), 6.0));
  // the break's edge lit from behind: the cloud's thin rims round it bright
  let rim = view.skyB.y * 0.6 * smoothstep(0.0, 0.5, parted) * (1.0 - parted) * pow(max(dot(rd, view.lightDir), 0.0), 4.0);
  let heavy = base * (1.0 - view.skyA.y * belly) * (0.92 + 0.25 * sun) + base * rim;
  var c = mix(thin, heavy, density);
  // scud (skyC = its cover, drift x and z in the deck's units a second): ragged, darker cloud far
  // lower, a few hundred metres up, racing under the deck and across the break
  if (view.skyC.x > 0.0) {
    let q2 = rd.xz / max(rd.y, 0.03) * (300.0 / (0.25 * view.skyA.z)) + view.skyC.yz * view.time;
    let s2 = ifbm(q2 + vec2f(57.0, 13.0)) * 0.65 + ifbm(q2 * 3.1 + vec2f(5.0, 71.0)) * 0.35;
    let scud = smoothstep(1.0 - view.skyC.x, 1.0 - view.skyC.x + 0.22, s2);
    // dark underneath, edges catching the light in the break
    let lit = 0.45 + 0.9 * parted * pow(max(dot(rd, view.lightDir), 0.0), 2.0) * (1.0 - scud);
    c = mix(c, base * 0.5 * lit, scud * 0.85);
  }
  return mix(base, c, smoothstep(0.0, 0.12, rd.y));
}

fn sky(rd: vec3f) -> vec3f {
  let sun = max(dot(rd, view.lightDir), 0.0);
  return skyDome(rd) + view.sunColor * vec3f(1.0, 0.92, 0.8) * pow(sun, 900.0) * 12.0;
}

// Procedural ground (view.floorKind, looks.ts), as hashes and noise of the floor position.
fn hash2(c: vec2f) -> f32 {
  return fract(sin(dot(c, vec2f(127.1, 311.7))) * 43758.5453);
}
fn hash22(c: vec2f) -> vec2f {
  return fract(sin(vec2f(dot(c, vec2f(127.1, 311.7)), dot(c, vec2f(269.5, 183.3)))) * 43758.5453);
}
fn valueNoise(q: vec2f) -> f32 {
  let c = floor(q);
  let f = q - c;
  let u = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash2(c), hash2(c + vec2f(1.0, 0.0)), u.x), mix(hash2(c + vec2f(0.0, 1.0)), hash2(c + vec2f(1.0, 1.0)), u.x), u.y);
}
fn fbm(q: vec2f) -> f32 {
  return valueNoise(q) * 0.5 + valueNoise(q * 2.03 + vec2f(17.0, 3.0)) * 0.3 + valueNoise(q * 4.1 + vec2f(5.0, 29.0)) * 0.2;
}
// Grout or joint lines of a grid of size cells, width wide: 1 on a line, 0 on a cell.
fn gridLines(q: vec2f, size: f32, width: f32, blur: f32) -> f32 {
  let g = abs(fract(q / size) - 0.5) * size;
  let edge = 0.5 * size - max(g.x, g.y);
  return 1.0 - smoothstep(width * 0.5, width * 0.5 + blur, edge);
}

// Rippled sand: long wind ripples, bent by noise, over patchy colour and a fine grain. far
// (0 near, 1 far) fades the detail out before it can alias.
fn sand(q: vec2f, a: vec3f, b: vec3f, far: f32) -> vec3f {
  let bend = fbm(q * 1.3) * 5.0;
  let ripple = pow(0.5 + 0.5 * sin(dot(q, vec2f(0.93, 0.37)) * 55.0 + bend), 2.0);
  let patches = fbm(q * 0.6 + vec2f(40.0, 0.0));
  // Far off, the ripples average out (their mean is 3/8).
  let t = mix(ripple * 0.55, 0.2, far) + patches * 0.45;
  let grain = (valueNoise(q * 160.0) - 0.5) * 0.12 * (1.0 - far);
  return mix(a, b, clamp(t, 0.0, 1.0)) * (1.0 + grain);
}

// Pool tiles: 12.5 cm, a dark lane stripe down the middle along x, grey grout.
fn poolTiles(q: vec2f, far: f32) -> vec3f {
  let tile = floor(q / 0.125);
  let lane = abs(q.y - view.domain.z * 0.5) < 0.125 && q.x > 0.25 && q.x < view.domain.x - 0.25;
  var col = select(view.floorA, view.floorB, lane) * (0.95 + 0.08 * hash2(tile));
  let grout = gridLines(q, 0.125, 0.008, 0.002 + far * 0.01) * (1.0 - far);
  return mix(col, vec3f(0.62, 0.66, 0.68), grout * 0.8);
}

// Paving slabs round the pool: 50 cm, every other row offset by half a slab.
fn deck(q: vec2f, far: f32) -> vec3f {
  let row = floor(q.y / 0.5);
  let s = vec2f(q.x + 0.25 * (row % 2.0), q.y);
  let slab = floor(s / 0.5);
  let col = mix(view.groundA, view.groundB, hash2(slab + vec2f(7.0, 0.0)) * 0.6 + fbm(q * 3.0) * 0.4);
  let joint = gridLines(s, 0.5, 0.012, 0.003 + far * 0.02) * (1.0 - far);
  return col * (1.0 - 0.35 * joint);
}

// Pebbles: a Voronoi pattern of rounded stones, each its own shade, dark in the gaps.
fn pebbles(q: vec2f, a: vec3f, b: vec3f, far: f32) -> vec3f {
  let s = q * 16.0;
  let c = floor(s);
  var d1 = 8.0;
  var d2 = 8.0;
  var id = vec2f(0.0);
  for (var j = -1; j <= 1; j = j + 1) {
    for (var i = -1; i <= 1; i = i + 1) {
      let n = c + vec2f(f32(i), f32(j));
      let r = n + 0.15 + 0.7 * hash22(n) - s;
      let d = dot(r, r);
      if (d < d1) { d2 = d1; d1 = d; id = n; } else if (d < d2) { d2 = d; }
    }
  }
  let gap = sqrt(d2) - sqrt(d1);
  let stone = mix(a, b, hash2(id)) * (0.85 + 0.3 * hash2(id + vec2f(3.0, 1.0)));
  // Rounded tops: lighter towards each stone's middle.
  let shade = mix(0.55, 1.0, smoothstep(0.0, 0.35, gap));
  let near = stone * shade * (0.92 + 0.16 * valueNoise(q * 90.0));
  return mix(near, mix(a, b, 0.5) * 0.85, far);
}

// The tank floor inside the tank's footprint, the ground outside it. t: the distance the
// camera ray travelled (for fading out detail the pixels can't hold).
fn floorColor(p: vec3f, t: f32) -> vec3f {
  let inside = all(p.xz >= vec2f(0.0)) && all(p.xz <= view.domain.xz);
  let far = smoothstep(3.0, 14.0, t);
  let kind = u32(view.floorKind + 0.5);
  if (kind == 1u) {
    // Wet sand under the water, dry sand round it (no seam: the colours blend at the walls).
    let edge = max(max(-p.x, p.x - view.domain.x), max(-p.z, p.z - view.domain.z));
    let wet = 1.0 - smoothstep(-0.05, 0.25, edge);
    let dry = sand(p.xz, view.groundA, view.groundB, far);
    let damp = sand(p.xz, view.floorA, view.floorB, far);
    return mix(dry, damp, wet);
  }
  if (kind == 2u) {
    if (inside) { return poolTiles(p.xz, far); }
    return deck(p.xz, far);
  }
  if (kind == 3u) {
    if (inside) { return pebbles(p.xz, view.floorA, view.floorB, far); }
    // Outside, coarser gravel fading into bare ground.
    let ground = mix(view.groundA, view.groundB, fbm(p.xz * 0.8));
    return mix(pebbles(p.xz * 0.7, view.groundA, view.groundB, far), ground, smoothstep(0.5, 3.0, length(max(abs(p.xz - view.domain.xz * 0.5) - view.domain.xz * 0.5, vec2f(0.0)))));
  }
  // Studio: 10 cm tiles in the tank, a checkered ground darkening into the distance.
  if (inside) {
    let g = abs(fract(p.xz / 0.1) - 0.5);
    let line = smoothstep(0.47, 0.5, max(g.x, g.y));
    return mix(view.floorA, view.floorB, line);
  }
  let c = floor(p.xz / 0.5);
  let checker = (i32(c.x) + i32(c.y)) & 1;
  let base = select(view.groundA, view.groundB, checker == 1);
  return base * (1.0 - 0.6 * smoothstep(4.0, 16.0, length(p.xz - view.domain.xz * 0.5)));
}

// Sunlight reaching a surface at p facing n, relative to the sun at normal incidence. The sun
// pass stores, per line towards the sun (indexed by where it meets the floor), the light that
// reached the first surface along it -- through the liquid, with its caustics and shadows --
// as irradiance on the floor; on any other surface it is that over the sun's height, times
// the cosine. Beyond the region the tank can affect, open sky -- or the open sea (openSun),
// which the texture fades into over its last SUN_FADE meters outside the tank (SEA_SUN_FADE
// with a sea), so the sea bed is lit the same either side of where the texture ends.
const SUN_FADE: f32 = 0.15;
const SEA_SUN_FADE: f32 = ${SEA_SUN_FADE.toFixed(2)};
fn sunAt(p: vec3f, n: vec3f) -> vec3f {
  let cosine = max(dot(n, view.lightDir), 0.0);
  let open = openSun(p) * cosine;
  let foot = p.xz - view.lightDir.xz * (p.y / view.lightDir.y);
  let uv = (foot - view.floorMin) / view.floorSize;
  if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) { return open; }
  let traced = textureSampleLevel(floorLight, fieldSampler, uv, 0.0).rgb / view.lightDir.y * cosine;
  if (all(p.xz >= vec2f(0.0)) && all(p.xz <= view.domain.xz)) { return traced; }
  let edge = min(foot - view.floorMin, view.floorMin + view.floorSize - foot);
  let fade = select(SUN_FADE, SEA_SUN_FADE, view.seaOn > 0.5);
  return mix(open, traced, smoothstep(view.voxel, view.voxel + fade, min(edge.x, edge.y)));
}

// Sunlight reaching p through the open sea, relative to the open sky's (1 above the sea): the
// share the surface lets through, Beer-Lambert absorption along the refracted path, and the
// swell's focusing -- the swell is a lens: under a trough (curving up) the light converges,
// under a crest it spreads. Landing points shift by depth (1 - 1/n) eta' from where the
// light came through, so the light is concentrated by 1 / (1 - depth (1 - 1/n) eta'') (the
// Laplacian of eta, over the area the light is spread across).
fn openSun(p: vec3f) -> vec3f {
  if (view.seaOn < 0.5) { return vec3f(1.0); }
  let offset = edgeOffset();
  // Where the line to the sun comes through the surface.
  var q = p;
  var h = view.seaLevel;
  for (var i = 0; i < 3; i = i + 1) {
    q = vec3f(p.x, 0.0, p.z) + vec3f(view.lightDir.x, 0.0, view.lightDir.z) / view.lightDir.y * (h - p.y);
    h = seaHeight(q, offset);
  }
  let depth = h - p.y;
  if (depth <= 0.0) { return vec3f(1.0); }
  let cosI = view.lightDir.y;
  let sinT = sqrt(1.0 - cosI * cosI) / WATER_IOR;
  let path = depth / sqrt(1.0 - sinT * sinT);
  // The detail focuses light too -- the open sea's caustics --, blurred over a share of the
  // depth (the sun is a disc, not a point; and at the simulated water's scale, so the two
  // sides of the seam look alike).
  let blur = 0.15 * depth;
  let detail = oceanDetailAt(q.xz, vec2f(blur, 0.0), vec2f(0.0, blur)).x;
  let curvature = swellRamp(view.time) * (swellLaplacian(q.xz, view.time) + detail);
  let focus = clamp(1.0 / max(1.0 - depth * (1.0 - 1.0 / WATER_IOR) * curvature, 1e-3), 0.4, 2.5);
  return (1.0 - fresnel(cosI, 1.0 / WATER_IOR)) * exp(-path * view.absorption) * focus;
}

${SOLID_RENDER_WGSL}

// Floor lighting: skylight (the look's ambient) everywhere, plus the sun.
const FLOOR_SUN = 0.7;

// The open sea outside the tank (scene.sea, ocean.ts): the swell the solver generates
// (swellWgsl), with the detail on it (oceanDetailAt).

// Over the first SEA_SEAM meters of the tank, the simulated water's surface runs into the
// open sea's (seaField), and the open sea's look is blended over it (fully at the tank's
// edge, not at all SEA_SEAM in): the simulated water there is driven towards the same wave
// (the solver's relaxation zone) but meets the tank's wall, so it never matches exactly.
const SEA_SEAM: f32 = ${seaSeam(ocean).toFixed(2)};
fn seaHeightNow(p: vec3f) -> f32 { return seaHeight(p, edgeOffset()); }
${seaFieldWgsl("view.seaOn > 0.5", seaSeam(ocean))}

// How far the simulated water at the tank's seaward edge stands above the analytic swell
// there: one slowly varying offset for the whole seam (seaEdgeSource).
fn edgeOffset() -> f32 { return seaEdge[0]; }

// How far out to sea the analytic surface takes to let go of the simulated water's height.
const SEA_JOIN: f32 = ${SEA_JOIN.toFixed(1)};

// The sea's surface height at p: the swell, raised or lowered to meet the simulated water at
// the tank's edge (FLIP water stands a little off its seeded level), letting go of it out to
// sea.
fn seaHeight(p: vec3f, offset: f32) -> f32 {
  let wave = view.seaLevel + swellRamp(view.time) * swellAt(p.xz, view.time).x + wakeAt(p.xz, 0.0).x;
  return wave + offset * exp(min(seaInward(p.xz), 0.0) / SEA_JOIN);
}

// The sea surface along the ray (up to tMax), or -1.
// (Each step evaluates every swell wave, and a pixel may trace a few rays to the sea: rays
// that cannot meet it are turned away first, and the steps stop once they settle.)
fn seaSurface(ro: vec3f, rd: vec3f, tMax: f32) -> f32 {
  if (view.seaOn < 0.5 || abs(rd.y) < 1e-5) { return -1.0; }
  let offset = edgeOffset();
  // The surface lies within reach of the still level: a ray above that band going up, or
  // below it going down, never meets it, and one blocked before the band doesn't either.
  let reach = SWELL_REACH + WAKE_REACH + abs(offset);
  let band = view.seaLevel + select(-reach, reach, rd.y < 0.0);
  if ((band - ro.y) / rd.y > tMax || (rd.y > 0.0 && ro.y > view.seaLevel + reach) || (rd.y < 0.0 && ro.y < view.seaLevel - reach)) { return -1.0; }
  var t = (view.seaLevel - ro.y) / rd.y;
  for (var i = 0; i < 4; i = i + 1) {
    let p = ro + rd * max(t, 0.0);
    let next = (seaHeight(p, offset) - ro.y) / rd.y;
    let settled = abs(next - t) < 1e-4;
    t = next;
    if (settled) { break; }
  }
  if (t <= 0.0 || t > tMax) { return -1.0; }
  return t;
}

// How much of the analytic sea shows at a point on its surface: all of it outside the tank,
// fading out across the seam.
fn seaShare(p: vec3f) -> f32 {
  let inside = all(p.xz >= vec2f(0.0)) && all(p.xz <= view.domain.xz);
  return select(1.0, max(1.0 - smoothstep(0.0, SEA_SEAM, seamInward(p.xz)), 1.0 - view.tankPresence), inside);
}

// Distance along the ray to the sea surface outside the tank's footprint (inside it, the
// simulated water is the sea), up to tMax, or -1. A ray that comes down through the sea's
// level inside the footprint -- where the simulated water at the edge stands a little lower
// -- and leaves it under the surface enters the sea there, at the tank's side. (It used to
// go on to the sea bed as if through air: a sand-coloured line along the seam.)
fn traceSea(ro: vec3f, rd: vec3f, tMax: f32) -> f32 {
  return seaFrom(ro, rd, tMax, seaSurface(ro, rd, tMax));
}

// traceSea for a ray whose crossing of the sea's surface (seaSurface) is already known.
fn seaFrom(ro: vec3f, rd: vec3f, tMax: f32, t: f32) -> f32 {
  if (t < 0.0) { return -1.0; }
  let p = ro + rd * t;
  if (all(p.xz >= vec2f(0.0)) && all(p.xz <= view.domain.xz)) {
    let out = boxHit(p, rd, vec3f(0.0, -1e3, 0.0), vec3f(view.domain.x, 1e3, view.domain.z)).y;
    let q = p + rd * out;
    if (t + out < tMax && q.y < seaHeight(q, edgeOffset())) { return t + out; }
    return -1.0;
  }
  return t;
}

// The ellipse one pixel covers on a level surface at distance t along rd, as its two axes
// in meters: along the ray, stretched as the ray grazes the surface (towards the horizon a
// pixel spans a long way across the water), and across it.
struct Footprint { along: vec2f, across: vec2f };
fn pixelFootprint(t: f32, rd: vec3f) -> Footprint {
  let width = 2.0 * t / (view.viewport.y * view.viewProj[1][1]);
  let dir = select(vec2f(1.0, 0.0), normalize(rd.xz), dot(rd.xz, rd.xz) > 1e-8);
  return Footprint(dir * width / max(abs(rd.y), 0.02), vec2f(-dir.y, dir.x) * width);
}

// The open sea's detail as a pixel at distance t along rd sees it (oceanDetailAt).
fn oceanDetailSeen(xz: vec2f, rd: vec3f, t: f32) -> vec4f {
  let footprint = pixelFootprint(t, rd);
  return oceanDetailAt(xz, footprint.along, footprint.across);
}

// The open sea's surface at p, seen from distance t along rd: its normal, and the variance of
// the slopes within the pixel that the normal averages away (per axis; a smooth sea's own
// SEA_ROUGHNESS added). Far off, many waves fall within a pixel: their tilt averages out
// (sampled at one point it aliases into stripes along the horizon), and the detail's mips
// hand what they average away to the variance -- a wider, dimmer sun glint.
const SEA_ROUGHNESS: f32 = 0.0025;
// The wind's gusts on a wind sea (none without wind): how rough its finer waves are at xz, about 1 on
// average -- patches tens of metres long and drawn out downwind, running with the wind (gusts travel
// at most of its speed), smoother lulls between them, and cat's-paws, small dark squalls, scattered
// across them. A sea under steady wind is evenly rough; a gale's is not.
fn seaGust(xz: vec2f, t: f32) -> f32 {
  if (SEA_WIND.z <= 0.0) { return 1.0; }
  let w = SEA_WIND.xy;
  let q = xz + view.seaOrigin;
  let a = vec2f(dot(q, w) - 0.7 * SEA_WIND.z * t, dot(q, vec2f(-w.y, w.x)));
  let big = ifbm(vec2f(a.x * 0.006, a.y * 0.014) + vec2f(31.0, 7.0));
  let paw = ifbm(vec2f(a.x * 0.03, a.y * 0.05) + vec2f(3.0, 41.0));
  return 0.4 + 1.1 * smoothstep(0.3, 0.72, big) + 0.7 * smoothstep(0.58, 0.8, paw);
}

fn seaNormal(p: vec3f, rd: vec3f, t: f32) -> vec4f {
  let footprint = pixelFootprint(t, rd);
  let gust = seaGust(p.xz, view.time);
  let detail = oceanDetailAt(p.xz, footprint.along, footprint.across) * vec4f(1.0, gust, gust, gust * gust);
  // Each swell wave fades by the footprint's long axis (the waves come in at all angles).
  // The wakes filtered to the pixel's size (its geometric mean: the long axis would blur them
  // towards the horizon long before the swell's own filtering does).
  let wake = wakeAt(p.xz, sqrt(length(footprint.along) * length(footprint.across))).yz;
  let slope = swellRamp(view.time) * (swellGradientFiltered(p.xz, view.time, length(footprint.along)) + detail.yz) + wake;
  return vec4f(normalize(vec3f(-slope.x, 1.0, -slope.y)), SEA_ROUGHNESS + swellRamp(view.time) * detail.w);
}

// A wind sea's foam (the open sea's whitecaps and streaks), 0..1 of the surface at xz (tank-relative)
// at time t; none without wind. The grid's own white water covers what it breaks; this is the rest of
// a gale's sea, out to the horizon: whitecaps where the swell stands highest or its choppy crests
// nearly fold over (swellFold), lingering behind the crest for a couple of seconds as it passes,
// broken into patches with holes; and streaks of old foam everywhere, drawn out along the wind
// (20-30 m by a few metres), drifting with it, as a lace of veins. It is drawn where the water rests
// (swellRest), so it rides the waves' orbits as real foam does, instead of the waves passing under
// it. Grows from nothing at 8 m/s of wind to full at 24 m/s.
fn seaFoam(xz: vec2f, t: f32) -> f32 {
  if (SEA_WIND.z <= 0.0 || SWELL_SIGMA <= 0.0) { return 0.0; }
  let strength = clamp((SEA_WIND.z - 8.0) / 16.0, 0.0, 1.0) * swellRamp(t);
  let q = swellRest(xz, t) + view.seaOrigin;
  let w = SEA_WIND.xy;
  // along the wind and across it, drifting with it, the streaks' path wandering
  var a = vec2f(dot(q, w) - 0.03 * SEA_WIND.z * t, dot(q, vec2f(-w.y, w.x)));
  a.y = a.y + 6.0 * (ifbm(a * 0.012 + vec2f(3.0, 9.0)) - 0.5);
  let streak = smoothstep(0.48, 0.72, ifbm(vec2f(a.x * 0.03, a.y * 0.22))) * smoothstep(0.3, 0.65, ifbm(vec2f(a.x * 0.09, a.y * 0.6) + vec2f(13.0, 5.0)));
  // the lace: veins along the noise's mid-level lines, stretched with the wind, at two sizes
  let v1 = 1.0 - abs(2.0 * ifbm(vec2f(a.x * 0.35, a.y * 0.9) + vec2f(5.0, 2.0)) - 1.0);
  let v2 = 1.0 - abs(2.0 * ifbm(vec2f(a.x * 1.1, a.y * 2.4) + vec2f(17.0, 23.0)) - 1.0);
  let lace = max(smoothstep(0.8, 0.95, v1), 0.7 * smoothstep(0.78, 0.94, v2));
  // (a choppy sea's crests squeeze the surface -- swellFold below 1 -- and break where it nearly folds)
  let h = max(swellHeight(xz, t) / SWELL_SIGMA, 2.0 * (1.0 - swellFold(xz, t)));
  let past = max(swellHeight(xz, t - 1.5) / SWELL_SIGMA, 2.0 * (1.0 - swellFold(xz, t - 1.5)));
  let fresh = smoothstep(1.3, 2.3, h);
  let aged = 0.6 * smoothstep(1.4, 2.4, past);
  let patches = smoothstep(0.3, 0.65, ifbm(q * 0.3 + vec2f(7.0, 31.0)));
  // a fresh cap nearly solid, with holes; as it ages it opens into the lace
  let holes = smoothstep(0.35, 0.6, ifbm(q * 1.7 + vec2f(29.0, 3.0)));
  let cap = max(fresh * mix(0.55, 1.0, holes), aged * mix(lace, 1.0, 0.3)) * patches;
  return clamp(strength * (cap + 0.9 * streak * mix(0.25, 1.0, lace)), 0.0, 1.0);
}

fn shadeSea(p: vec3f, rd: vec3f, t: f32) -> vec3f {
  let surface = seaNormal(p, rd, t);
  let n = surface.xyz;
  let cosI = clamp(-dot(rd, n), 0.0, 1.0);
  let F = fresnel(cosI, 1.0 / WATER_IOR);
  // Below: the sea bed through the water, fading into the water's own colour with depth.
  let down = refract(rd, n, 1.0 / WATER_IOR);
  var below = view.deep;
  let tBed = traceSolid(p, down, 20.0);
  if (tBed >= 0.0) {
    let T = exp(-tBed * view.absorption);
    below = shadeSolidSimple(p + down * tBed, down, t + tBed) * T + view.deep * (1.0 - T);
  }
  // The sun's glint: a lobe as wide as the slopes vary (a Phong exponent 1 / variance - 2,
  // scaled to keep its energy as it widens).
  let variance = surface.w;
  let spec = pow(max(dot(reflect(rd, n), view.lightDir), 0.0), 1.0 / variance - 2.0) * 3.0 * SEA_ROUGHNESS / variance;
  return F * skyDome(reflect(rd, n)) + (1.0 - F) * below + view.sunColor * spec;
}

// The boat (wakes.ts): a white hull with a dark band at the water, lit by the sky and sun.
fn shadeBoat(p: vec3f, rd: vec3f) -> vec3f {
  let n = boatNormal(p);
  let y = p.y - view.seaLevel;
  let albedo = select(vec3f(0.85, 0.84, 0.8), vec3f(0.12, 0.16, 0.22), y < 0.15);
  let lit = view.ambient * (0.6 + 0.4 * n.y) + view.sunColor * max(dot(n, view.lightDir), 0.0);
  return albedo * lit + 0.04 * skyDome(reflect(rd, n));
}

// What a reflection off the liquid or the glass shows: as background(), without the solids'
// contact shadows and occlusion. (background is the costliest thing in this shader; GPU
// compilers inline every call, and called at every interface it made the shader take tens of
// seconds to compile -- long enough for Chrome's GPU watchdog to kill the page. So the full
// version has one call site, in fragmentMain.)
fn environment(ro: vec3f, rd: vec3f) -> vec3f {
  let tFloor = select(1e30, -ro.y / rd.y, rd.y < -1e-4 && !ABYSS);
  let tSolid = traceSolid(ro, rd, tFloor);
  let tSea = traceSea(ro, rd, select(tFloor, tSolid, tSolid >= 0.0));
  let tBoat = boatHit(ro, rd);
  if (tBoat >= 0.0 && (tSea < 0.0 || tBoat < tSea)) {
    return mix(skyDome(rd), shadeBoat(ro + rd * tBoat, rd), exp(-tBoat * view.fog));
  }
  if (tSea >= 0.0) {
    return mix(skyDome(rd), shadeSea(ro + rd * tSea, rd, tSea), exp(-tSea * view.fog));
  }
  if (tSolid >= 0.0) {
    return mix(skyDome(rd), shadeSolidSimple(ro + rd * tSolid, rd, tSolid), exp(-tSolid * view.fog));
  }
  if (tFloor < 1e30) {
    let p = ro + rd * tFloor;
    let lit = view.ambient + FLOOR_SUN * view.sunColor * sunAt(p, vec3f(0.0, 1.0, 0.0));
    return mix(skyDome(rd), floorColor(p, tFloor) * lit, exp(-tFloor * view.fog));
  }
  return skyDome(rd);
}

// Whatever lies along a ray that isn't liquid: a solid, the open sea, the floor or ground,
// else sky. Glass walls are the caller's.
fn background(ro: vec3f, rd: vec3f, inSea: bool, knownSea: f32) -> vec3f {
  // Out of the tank's side in the liquid (inSea), or below the open sea's surface: still in
  // the water, which goes on absorbing until the sea bed (or the surface, from below). Out
  // into clear air there, the sea bed showed brighter just outside the tank than just inside
  // -- a sand-coloured line along the seam, where the simulated water stands a little above
  // the open sea's surface and rays through its top layer left above it.
  let onSide = !(all(ro.xz > vec2f(1e-4)) && all(ro.xz < view.domain.xz - vec2f(1e-4)));
  let underSea = inSea || (view.seaOn > 0.5 && onSide && ro.y < seaHeight(ro, edgeOffset()));
  let tFloor = select(1e30, -ro.y / rd.y, rd.y < -1e-4 && !ABYSS);
  let tSolid = traceSolid(ro, rd, tFloor);
  var tSea = -1.0;
  // (knownSea: the camera ray's own, when that is this ray: -2 if not.)
  if (!underSea) { tSea = select(traceSea(ro, rd, select(tFloor, tSolid, tSolid >= 0.0)), knownSea, knownSea > -1.5); }
  let skyColor = sky(rd);
  var color = skyColor;
  var t = 1e30;
  let tBoat = select(-1.0, boatHit(ro, rd), !underSea);
  if (tBoat >= 0.0 && (tSea < 0.0 || tBoat < tSea)) {
    t = tBoat;
    color = shadeBoat(ro + rd * t, rd);
  } else if (tSea >= 0.0) {
    t = tSea;
    color = shadeSea(ro + rd * t, rd, t);
  } else if (tSolid >= 0.0) {
    t = tSolid;
    color = shadeSolid(ro + rd * t, rd, t);
  } else if (tFloor < 1e30) {
    t = tFloor;
    let p = ro + rd * t;
    let up = vec3f(0.0, 1.0, 0.0);
    let lit = view.ambient * solidOcclusion(p, up) + FLOOR_SUN * view.sunColor * sunAt(p, up) * solidShadow(p, view.lightDir);
    color = floorColor(p, t) * lit;
  }
  if (underSea) {
    if (rd.y > 1e-4) {
      let tUp = max(seaHeight(ro, edgeOffset()) - ro.y, 0.0) / rd.y;
      if (tUp < t) {
        t = tUp;
        color = inLiquidAmbient(rd);
      }
    }
    let T = exp(-min(t, 1e3) * view.absorption);
    return color * T + view.deep * (1.0 - T);
  }
  return mix(skyColor, color, exp(-t * view.fog));
}

// A vertical glass tube: bright along its silhouette (where the ray grazes the wall) and
// around its two end rims.
fn cylinderGlow(ro: vec3f, rd: vec3f, axisXZ: vec2f, radius: f32, y0: f32, y1: f32) -> f32 {
  let o = ro.xz - axisXZ;
  let d = rd.xz;
  let dd = max(dot(d, d), 1e-8);
  let tc = -dot(o, d) / dd;
  var glow = 0.0;
  if (tc > 0.0) {
    let y = ro.y + rd.y * tc;
    let miss = abs(length(o + d * tc) - radius);
    if (y >= y0 && y <= y1) { glow = glow + (1.0 - smoothstep(0.0, 0.003 * tc, miss)) * 0.6; }
  }
  for (var k = 0; k < 2; k = k + 1) {
    let yr = select(y1, y0, k == 0);
    if (abs(rd.y) < 1e-5) { continue; }
    let t = (yr - ro.y) / rd.y;
    if (t <= 0.0) { continue; }
    let miss = abs(length(o + d * t) - radius);
    glow = glow + (1.0 - smoothstep(0.0, 0.004 * t, miss)) * 0.5;
  }
  return glow;
}

fn glassGlow(ro: vec3f, rd: vec3f) -> f32 {
  var glow = 0.0;
  for (var i = 0u; i < view.glassCount; i = i + 1u) {
    let a = glass[2u * i];
    let b = glass[2u * i + 1u];
    if (a.w > 0.5) { glow = glow + cylinderGlow(ro, rd, a.xz, b.x, a.y, b.y); }
  }
  return glow;
}

// A glass box's four side walls, as slabs of real glass just outside it (open at the top, the
// bottom on the ground): each reflects (Fresnel, both faces) and absorbs along the path
// through it -- little face on, a deep green looking along a wall, as at its top rim and the
// corners. Refraction's sideways shift through so thin a slab is left out.
const GLASS_IOR: f32 = 1.5;
// Soda-lime glass's absorption per meter: green through a long path.
const GLASS_ABSORPTION = vec3f(1.2, 0.25, 0.7);
// Wall thickness as a fraction of the box's narrower side (1.2 cm for a 1 m tank).
const GLASS_THICKNESS: f32 = 0.012;

struct GlassLayer {
  // What the glass passes of the light behind it, and the light it reflects towards the eye.
  transmit: vec3f,
  reflected: vec3f,
};

// Outward normal of the face of box [lo, hi] a ray enters through.
fn entryFace(ro: vec3f, rd: vec3f, lo: vec3f, hi: vec3f) -> vec3f {
  let inv = 1.0 / rd;
  let tNear = min((lo - ro) * inv, (hi - ro) * inv);
  if (tNear.x >= tNear.y && tNear.x >= tNear.z) { return vec3f(-sign(rd.x), 0.0, 0.0); }
  if (tNear.y >= tNear.z) { return vec3f(0.0, -sign(rd.y), 0.0); }
  return vec3f(0.0, 0.0, -sign(rd.z));
}

// One wall: a slab thin along axis "thin" (0: x, 2: z), w thick.
fn addSlab(ro: vec3f, rd: vec3f, lo: vec3f, hi: vec3f, thin: i32, w: f32, tMax: f32, layer: ptr<function, GlassLayer>) {
  // Far off, the rim and the ends -- faces only w wide -- are thinner than a pixel, and hit
  // or missed pixel by pixel they break into a dotted line. So the slab is grown across by a
  // pixel's footprint (g), and the rim and ends weighed by the share of it that is glass.
  let pixel = 2.0 / (view.viewport.y * view.viewProj[1][1]);
  let g = pixel * distance(ro, clamp(ro, lo, hi));
  var grow = vec3f(0.0);
  grow[thin] = g;
  let h = boxHit(ro, rd, lo - grow, hi + grow);
  if (h.x >= h.y || h.x >= tMax) { return; }
  let share = w / (w + 2.0 * g);
  let path = h.y - h.x;
  // Across the wall, the grown slab's path is the glass's over its share.
  let absorb = exp(-GLASS_ABSORPTION * path * share);
  // Starting inside the slab (a ray leaving the liquid through the wall): no entry face.
  var R = 0.0;
  var reflected = vec3f(0.0);
  if (h.x > 0.0) {
    let n = entryFace(ro, rd, lo - grow, hi + grow);
    if (abs(n[thin]) < 0.5) {
      // The rim and ends darken and tint what is behind them but reflect nothing: their
      // glints, a pixel tall at most, flickered along the rim as a row of bright dashes.
      (*layer).transmit = (*layer).transmit * mix(vec3f(1.0), exp(-GLASS_ABSORPTION * path), share);
      return;
    }
    R = fresnel(abs(dot(rd, n)), 1.0 / GLASS_IOR);
    // Reflected at the near face, or at the far one and back out through the glass.
    let reflectance = R + (1.0 - R) * (1.0 - R) * R * absorb * absorb;
    reflected = reflectance * environment(ro + rd * h.x, reflect(rd, n));
  }
  (*layer).reflected = (*layer).reflected + (*layer).transmit * reflected;
  (*layer).transmit = (*layer).transmit * (1.0 - R) * (1.0 - R) * absorb;
}

// What the glass walls along a ray pass (absorption and both faces' Fresnel losses), without
// their reflections.
fn glassTransmit(ro: vec3f, rd: vec3f) -> vec3f {
  var transmit = vec3f(1.0);
  for (var i = 0u; i < view.glassCount; i = i + 1u) {
    let a = glass[2u * i];
    if (a.w > 0.5) { continue; }
    let lo = a.xyz;
    let hi = glass[2u * i + 1u].xyz;
    let w = GLASS_THICKNESS * min(hi.x - lo.x, hi.z - lo.z);
    let h = boxHit(ro, rd, lo - vec3f(w, 0.0, w), hi + vec3f(w, 0.0, w));
    if (h.x >= h.y) { continue; }
    // Leaving through one wall: its thickness along the ray, two faces.
    let inner = boxHit(ro, rd, lo, hi);
    let path = max(h.y - max(inner.y, h.x), 0.0);
    let R = fresnel(clamp(abs(dot(rd, boxExitNormal(ro, rd))), 0.0, 1.0), 1.0 / GLASS_IOR);
    transmit = transmit * (1.0 - R) * (1.0 - R) * exp(-GLASS_ABSORPTION * path);
  }
  return transmit;
}

// The glass walls along a ray, up to distance tMax (in any order: where two walls overlap
// along one ray, the second's reflection is weighted as if it came first).
fn glassWalls(ro: vec3f, rd: vec3f, tMax: f32) -> GlassLayer {
  var layer = GlassLayer(vec3f(1.0), vec3f(0.0));
  for (var i = 0u; i < view.glassCount; i = i + 1u) {
    let a = glass[2u * i];
    if (a.w > 0.5) { continue; }
    let lo = a.xyz;
    let hi = glass[2u * i + 1u].xyz;
    let w = GLASS_THICKNESS * min(hi.x - lo.x, hi.z - lo.z);
    // The x walls run the full depth, corners included; the z walls fit between them. (One
    // call in a loop, not four: addSlab shades a reflection, and each call is inlined.)
    for (var k = 0; k < 4; k = k + 1) {
      var sLo = vec3f(lo.x, lo.y, lo.z - w);
      var sHi = vec3f(hi.x, hi.y, lo.z);
      var thin = 2;
      if (k == 0) { sLo = vec3f(lo.x - w, lo.y, lo.z - w); sHi = vec3f(lo.x, hi.y, hi.z + w); thin = 0; }
      if (k == 1) { sLo = vec3f(hi.x, lo.y, lo.z - w); sHi = vec3f(hi.x + w, hi.y, hi.z + w); thin = 0; }
      if (k == 3) { sLo = vec3f(lo.x, lo.y, hi.z); sHi = vec3f(hi.x, hi.y, hi.z + w); }
      addSlab(ro, rd, sLo, sHi, thin, w, tMax, &layer);
    }
  }
  return layer;
}



${OPTICS_WGSL}
// Interfaces followed per pixel (surface, bubble walls, the far side...), and the density
// samples all of the secondary marches may spend together.
const MAX_INTERFACES = 5;
const MARCH_BUDGET = 480;

// White water (field.g, see whitewater.ts): a bright, rough, scattering white -- lit from the
// sun with a soft wrap (foam is translucent) plus the sky.
const FOAM_ALBEDO = vec3f(0.92, 0.95, 0.97);
// ---- Foam lace ----
// Foam is a froth of bubbles: dense, it's a solid white crust; thinning, the bubbles pop and it
// opens into holes and strands -- lace. The pattern is cellular noise (F2 - F1: zero on the
// walls between cells) in two octaves, LACE_BIG holes in LACE_SMALL bubbles, and how much of
// it shows follows the foam's amount. It moves with the water by flow mapping (Vlachos 2010):
// two copies carried along the surface flow for a LACE_PERIOD each, half a period apart, each
// fading out before it has been dragged far enough to smear (and reseeded unseen), so the
// lace drifts and stretches with the flow without ever piling up distortion.
const LACE_BIG: f32 = 0.035;
const LACE_SMALL: f32 = 0.011;
const LACE_PERIOD: f32 = 0.5;

fn laceHash(c: vec3i) -> vec3f {
  var h = vec3u(c) * vec3u(1597334677u, 3812015801u, 2798796415u);
  h = (h.x ^ h.y ^ h.z) * vec3u(1597334677u, 3812015801u, 2798796415u) + vec3u(h.zxy >> vec3u(16u));
  h = h * vec3u(747796405u) + vec3u(2891336453u);
  return vec3f(h >> vec3u(8u)) / 16777216.0;
}

// How close q is to a wall between cells: 1 on a wall, 0 in a cell's open middle.
fn cellWalls(q: vec3f) -> f32 {
  let base = vec3i(floor(q));
  var f1 = 9.0;
  var f2 = 9.0;
  for (var z = -1; z <= 1; z = z + 1) {
    for (var y = -1; y <= 1; y = y + 1) {
      for (var x = -1; x <= 1; x = x + 1) {
        let cell = base + vec3i(x, y, z);
        let d = distance(q, vec3f(cell) + laceHash(cell));
        if (d < f1) { f2 = f1; f1 = d; } else if (d < f2) { f2 = d; }
      }
    }
  }
  return 1.0 - smoothstep(0.04, 0.45, f2 - f1);
}

// The lace at q (world, already flow-mapped): 1 where foam would stay longest. Each octave
// fades to its mean once its cells shrink to a few pixels (footprint: a pixel's width there),
// or move more than about a cell a frame (travel: metres a frame) -- which a camera would blur,
// and which unblurred reads as noise, not motion.
fn laceFade(cellSize: f32, footprint: f32, travel: f32) -> f32 {
  return max(smoothstep(0.05, 0.2, footprint / cellSize), smoothstep(0.5, 1.5, travel / cellSize));
}
fn lace(q: vec3f, footprint: f32, travel: f32) -> f32 {
  let big = mix(cellWalls(q / LACE_BIG), 0.45, laceFade(LACE_BIG, footprint, travel));
  let small = mix(cellWalls(q / LACE_SMALL + vec3f(17.3)), 0.45, laceFade(LACE_SMALL, footprint, travel));
  return big * 0.65 + small * 0.35 + 0.25 * big * small;
}

// How much of the surface foam covers at p (normal n, foam amount from the field, the camera
// distance t).
// Returns the cover and the lace pattern itself (dense foam is shaded by it: a crust of bubbles,
// not flat white).
fn foamLace(p: vec3f, n: vec3f, foam: f32, t: f32) -> vec2f {
  let amount = smoothstep(FOAM_COVER_LOW, FOAM_COVER_HIGH, foam);
  if (amount <= 0.0) { return vec2f(0.0); }
  let footprint = 2.0 * t / (view.viewProj[1][1] * view.viewport.y);
  // The flow smoothed over a couple of cells: the lace follows the current, not each cell's
  // turbulence (which shears its cells into slivers within a period).
  let cell = 2.0 * view.voxel * 2.0 / view.domain;
  let uvw = p / view.domain;
  var v = textureSampleLevel(flow, fieldSampler, uvw, 0.0).xyz * 2.0;
  for (var axis = 0; axis < 3; axis = axis + 1) {
    var o = vec3f(0.0);
    o[axis] = cell[axis];
    v = v + textureSampleLevel(flow, fieldSampler, uvw + o, 0.0).xyz + textureSampleLevel(flow, fieldSampler, uvw - o, 0.0).xyz;
  }
  v = v / 8.0;
  let along = v - n * dot(v, n);
  let cycle = view.time / LACE_PERIOD;
  var pattern = 0.0;
  for (var i = 0; i < 2; i = i + 1) {
    let shifted = cycle + 0.5 * f32(i);
    let phase = fract(shifted);
    let seed = laceHash(vec3i(i32(floor(shifted)), i, 7)) * 50.0;
    let weight = 1.0 - abs(2.0 * phase - 1.0);
    pattern = pattern + weight * lace(p - along * phase * LACE_PERIOD + seed, footprint, length(along) / 60.0);
  }
  // Dense foam (amount 1) covers everything; less of it keeps only the lace's strongest parts,
  // over a thin film of what has already burst.
  let strands = smoothstep(-0.1, 0.3, pattern + 1.2 * amount - 1.0);
  return vec2f(FOAM_COVER_MAX * max(strands, 0.2 * amount), pattern);
}

// The sun's highlight on the liquid: a Phong lobe as sharp as still water's, widened where the
// surface is rough at the scale of a few voxels. Toksvig (2005): normals averaged over a
// footprint give a shorter mean the more they disagree, and the lobe's exponent shrinks with
// it (its peak too, keeping its energy). Here the average is of the 3-voxel normal and a
// 6-voxel one: FLIP noise on the surface, which the wider one smooths away, spreads and dims
// the glint instead of flicking a pinpoint between pixels from frame to frame.
const HIGHLIGHT_POWER: f32 = 400.0;
fn sunHighlight(p: vec3f, n: vec3f, rd: vec3f) -> f32 {
  let e = view.voxel * 6.0;
  let g = -vec3f(
    densityAt(p + vec3f(e, 0.0, 0.0)) - densityAt(p - vec3f(e, 0.0, 0.0)),
    densityAt(p + vec3f(0.0, e, 0.0)) - densityAt(p - vec3f(0.0, e, 0.0)),
    densityAt(p + vec3f(0.0, 0.0, e)) - densityAt(p - vec3f(0.0, 0.0, e)),
  );
  let wide = select(n, normalize(g), dot(g, g) > 1e-12);
  let mean = n + wide;
  let coherence = clamp(length(mean) * 0.5, 0.0, 1.0);
  let power = coherence * HIGHLIGHT_POWER / (coherence + HIGHLIGHT_POWER * (1.0 - coherence));
  let lobe = pow(max(dot(reflect(rd, normalize(mean)), view.lightDir), 0.0), power);
  return lobe * 3.0 * (power + 1.0) / (HIGHLIGHT_POWER + 1.0);
}

fn foamShade(n: vec3f) -> vec3f {
  let wrap = clamp((dot(n, view.lightDir) + 0.4) / 1.4, 0.0, 1.0);
  return FOAM_ALBEDO * (view.ambient + 0.75 * wrap * view.sunColor) + sky(vec3f(0.0, 1.0, 0.0)) * 0.12;
}
// Opacity from accumulated foam (field.g summed along a path, in voxels).
fn foamOpacity(amount: f32) -> f32 { return 1.0 - exp(-amount * 0.9); }
// Foam on the surface covers it or it doesn't (foamLace): a thin trace leaves the water clear,
// dense foam is solid white (as 1 - exp it was a translucent haze everywhere). Never quite opaque: churning water stays readable as water under dense foam.
const FOAM_COVER_MAX: f32 = 0.9;
const FOAM_COVER_LOW: f32 = 0.2;
const FOAM_COVER_HIGH: f32 = 0.6;

// What light arriving along a ray that stays inside the liquid looks like, without tracing
// it further: the liquid's own scattered colour plus a little of the sky from above.
fn inLiquidAmbient(rd: vec3f) -> vec3f {
  return view.deep * 1.6 + sky(rd) * 0.12 * max(rd.y, 0.0);
}

// Light arriving at a liquid surface point p along camera ray rd (n: the surface normal),
// following the refracted path through as many liquid/air interfaces as it crosses: bubble
// walls, the far side of a splash, the underside of the surface. At each one the reflected
// part is added (Fresnel) and the transmitted part followed, except on total internal
// reflection -- which is what makes bubbles look like bright silvery pockets rather than
// holes -- where the reflected ray is followed instead. Absorption (Beer-Lambert) and the
// liquid's scattered colour accumulate over every stretch travelled through liquid.
//
// Where the path leaves -- out of the tank, to a solid -- what lies beyond is the caller's to
// shade (background has one call site; see environment): the result carries the exit ray.
struct Traced {
  color: vec3f,
  throughput: vec3f,
  p: vec3f,
  d: vec3f,
  // 0: nothing more to add; 1: out of the tank (through any glass); 2: onto a solid; 4: out
  // of the tank's side in the liquid, into the open sea.
  exit: u32,
};
fn traceInterfaces(p0: vec3f, rd0: vec3f, n0: vec3f) -> Traced {
  var color = vec3f(0.0);
  var throughput = vec3f(1.0);
  var p = p0;
  var d = rd0;
  var n = n0;
  var inLiquid = false;
  var budget = MARCH_BUDGET;
  for (var event = 0; event < MAX_INTERFACES; event = event + 1) {
    // The interface at p: split into reflected and transmitted light.
    let facing = select(n, -n, inLiquid);
    let eta = select(1.0 / WATER_IOR, WATER_IOR, inLiquid);
    let cosI = clamp(-dot(d, facing), 0.0, 1.0);
    let F = fresnel(cosI, eta);
    let r = reflect(d, facing);
    if (F >= 1.0) {
      // Total internal reflection: stay in the liquid, follow the mirror direction.
      d = r;
    } else {
      // The reflected part is shaded without tracing it further.
      let reflected = select(environment(p, r), inLiquidAmbient(r), inLiquid);
      color = color + throughput * F * reflected;
      throughput = throughput * (1.0 - F);
      d = refract(d, facing, eta);
      inLiquid = !inLiquid;
    }

    // Travel through the new medium to the next interface, out of the tank, or to a solid.
    let tankT = boxHit(p, d, vec3f(0.0), view.domain).y;
    let solidT = traceSolid(p, d, tankT);
    let exitT = select(tankT, solidT, solidT >= 0.0);
    let stepLen = view.voxel * select(0.8, 1.25, inLiquid);
    var t = view.voxel * 0.75;
    var prevT = 0.0;
    var crossed = false;
    // Bubbles: white water met while travelling through the liquid.
    var bubbles = 0.0;
    // Only a sample that read nothing at all looks for an empty block to skip.
    var empty = !inLiquid;
    loop {
      if (t > exitT || budget <= 0) { break; }
      budget = budget - 1;
      if (empty) {
        let skip = emptySkip(p + d * t, d);
        if (skip > 0.0) {
          t = t + skip;
          prevT = t;
          continue;
        }
      }
      let sample = fieldAt(p + d * t);
      empty = sample.r == 0.0;
      let inside = sample.r >= view.iso;
      if (inside != inLiquid) { crossed = true; break; }
      if (inLiquid) { bubbles = bubbles + sample.g * stepLen / view.voxel; }
      prevT = t;
      t = t + stepLen;
    }
    if (bubbles > 0.0) {
      let a = foamOpacity(bubbles * 0.3);
      color = color + throughput * a * foamShade(vec3f(0.0, 1.0, 0.0)) * 0.6;
      throughput = throughput * (1.0 - a);
    }
    if (crossed) {
      var a = prevT;
      var b = t;
      for (var j = 0; j < 5; j = j + 1) {
        let m = 0.5 * (a + b);
        if ((densityAt(p + d * m) >= view.iso) != inLiquid) { b = m; } else { a = m; }
      }
      t = b;
    } else {
      t = max(min(t, exitT), 0.0);
    }
    if (inLiquid) {
      let T = exp(-t * view.absorption);
      color = color + throughput * (1.0 - T) * view.deep;
      throughput = throughput * T;
    }
    p = p + d * t;
    if (!crossed) {
      // A solid (seen through liquid or air), out through the glass (or into the open sea),
      // or out of budget.
      var exit = select(1u, 2u, solidT >= 0.0 && budget > 0);
      if (exit == 1u && inLiquid && view.seaOn > 0.5 && boxExitNormal(p - d * t, d).y == 0.0) { exit = 4u; }
      // Down through the floor of a bottomless sea: water all the way.
      if (ABYSS && exit == 1u && inLiquid && boxExitNormal(p - d * t, d).y < -0.5) { return Traced(color + throughput * view.deep, throughput, p, d, 0u); }
      return Traced(color, throughput, p, d, exit);
    }
    n = surfaceNormal(p);
    if (max(throughput.x, max(throughput.y, throughput.z)) < 0.01) { return Traced(color, throughput, p, d, 0u); }
  }
  // Ran out of interfaces: finish with the medium's own look.
  return Traced(color + throughput * select(skyDome(d), inLiquidAmbient(d), inLiquid), throughput, p, d, 0u);
}

`;
}


/** Spray (white water in the air, whitewater.ts) as camera-facing discs, drawn after the
 * raymarch and depth-tested against the liquid surface it wrote. A droplet is `sprayRadius`
 * across in the world; one smaller than SPRAY_MIN_PX on screen is drawn at that size with
 * its alpha cut by the area ratio, so fine spray stays fine without shimmering. Each fades
 * out over its last half second. One instance per ring slot; the rest collapse off screen. */
/** Spray droplets as sprites. `source` "whitewater": the white water's spray (whitewater.ts;
 * pos.w its life, vel.w its air). "liquid": the two-fluid solver's dispersed water particles
 * (unifluids.ts; the list holds only those, and pos.w is ST-FLIP's time residual). */
export function spraySource(source: "whitewater" | "liquid" = "whitewater"): string {
  const liquid = source === "liquid";
  return /* wgsl */ `
${VIEW.wgsl("View")}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<storage, read> positions: array<vec4f>;
@group(0) @binding(2) var<storage, read> velocities: array<vec4f>;
@group(0) @binding(3) var<storage, read> sprayList: array<u32>;
@group(0) @binding(4) var field: texture_3d<f32>;
@group(0) @binding(5) var fieldSampler: sampler;

// Below this many pixels across, a droplet is drawn this big and correspondingly fainter: a
// sprite narrower than the pixel spacing covers anywhere from none to four pixel centres as it
// moves, so its total brightness would flicker from frame to frame.
const SPRAY_MIN_PX: f32 = 1.5;

struct SprayOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
  @location(1) alpha: f32,
  // Half the streak's length, in droplet radii (uv's units).
  @location(2) streak: f32,
};

// Droplets are drawn as they would be filmed, blurred along their path over SPRAY_SHUTTER
// seconds (a 180-degree shutter at 60 fps): a fast droplet is a short streak, not a ball.
const SPRAY_SHUTTER: f32 = 1.0 / 120.0;

@vertex
fn vertexMain(@builtin(vertex_index) v: u32, @builtin(instance_index) instance: u32) -> SprayOut {
  let i = sprayList[instance];
  var out: SprayOut;
  out.pos = vec4f(2.0, 2.0, 2.0, 1.0);
  out.uv = vec2f(0.0);
  out.alpha = 0.0;
  out.streak = 0.0;
  let pos4 = positions[i];
${
  liquid
    ? `  // Every listed particle is dispersed (dead ones never are).
  let air = 1.0;
  let life = 1.0;
  if (pos4.x < 0.0) { return out; }`
    : `  // Drawn by its air (whitewater.ts AIR_SCALE): it eases in and out as it becomes and stops being spray.
  let air = fract(velocities[i].w) / ${AIR_SCALE.toFixed(3)};
  let life = clamp(pos4.w / 0.5, 0.0, 1.0);
  if (pos4.w <= 0.0 || air < 0.05) { return out; }`
}
  let clip = view.viewProj * vec4f(pos4.xyz, 1.0);
  if (clip.w <= 0.0) { return out; }
  // On-screen radius: world radius times the projection's y scale over depth, in pixels.
  let px = view.sprayRadius * view.viewProj[1][1] / clip.w * 0.5 * view.viewport.y;
  let drawn = max(px, SPRAY_MIN_PX);
  // The path on screen over the shutter, in pixels, ending at the droplet.
  let before = view.viewProj * vec4f(pos4.xyz - velocities[i].xyz * SPRAY_SHUTTER, 1.0);
  var path = vec2f(0.0);
  if (before.w > 0.0) { path = (clip.xy / clip.w - before.xy / before.w) * 0.5 * view.viewport; }
  let len = length(path);
  let axis = select(vec2f(1.0, 0.0), path / max(len, 1e-6), len > 1e-3);
  let half = 0.5 * len;
  let corners = array<vec2f, 6>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0), vec2f(-1.0, 1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0));
  let corner = corners[v];
  // A capsule around the path: the quad half + drawn long, drawn wide, centred mid-path.
  let offset = axis * (corner.x * (half + drawn) - half) + vec2f(-axis.y, axis.x) * corner.y * drawn;
  out.pos = vec4f(clip.xy + offset * 2.0 / view.viewport * clip.w, clip.z, clip.w);
  out.uv = vec2f(corner.x * (half + drawn), corner.y * drawn) / drawn;
  out.streak = half / drawn;
  // A droplet becomes spray the moment it leaves the liquid; fading it in over the surface's
  // own falloff (the field's density) makes it emerge rather than pop into view.
  let liquid = textureSampleLevel(field, fieldSampler, pos4.xyz / view.domain, 0.0).r;
  let emerged = 1.0 - smoothstep(0.15, view.iso, liquid);
  // The droplet's light spread along its streak -- partly: spread fully (a disc's area over the
  // capsule's), fast spray all but vanishes, which film doesn't show either (droplets catch
  // the light along their path).
  let spread = inverseSqrt(1.0 + 4.0 * out.streak / 3.14159265);
  out.alpha = min(1.0, (px / drawn) * (px / drawn)) * life * emerged * spread * view.tankPresence * smoothstep(0.0, 1.0, air);
  return out;
}

@fragment
fn fragmentMain(in: SprayOut) -> @location(0) vec4f {
  // Distance from the streak's centre line, in droplet radii.
  let along = max(abs(in.uv.x) - in.streak, 0.0);
  let r2 = along * along + in.uv.y * in.uv.y;
  if (r2 > 1.0) { discard; }
  // A small lit sphere: the side facing the light brighter, the rim soft.
  // (In display space, like the raymarch's tone-mapped output: spray reads near white.)
  let lit = 0.88 + 0.12 * clamp(0.5 + 0.5 * in.uv.y, 0.0, 1.0);
  let a = in.alpha * 0.9 * (1.0 - smoothstep(0.0, 1.0, r2));
  return vec4f(view.sprayTint * lit * a, a);
}
`;
}
