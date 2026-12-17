// Drawing the fuel: grass blades and logs/sticks, as real geometry with a depth buffer, before
// the volume -- the ray march then stops at it and composites it behind the flames and smoke.
//
// Everything reads the fuel's own state, per cell (the solver's 3D fuel buffers):
//   grass  tufts of blades over every grass column, shaped as Loom's grass field shapes them
//          (src/view3d/grass in Loom: four species, a seed stalk now and then, cubic Bezier
//          blades with per-species width profiles and curl), as tall as the pile and shrinking
//          with the fuel left (burnt grass is stubble, then nothing); straw, charring black as
//          it heats, glowing at its own temperature
//   wood   the scene's / user's pieces (FuelPiece: logs, kindling, a tree's limbs and twigs),
//          each ring thinner as the fuel in its cell is used up; bark charring, ember cracks
//   leaves a tree's leaves (lobed, two-sided, translucent), scorching brown, charring, and
//          gone as their cell's fine fuel burns (they are the first of it to go)
// Lit like the ground: the fire's own light (fluence), sun, sky.
import { renderPipeline } from "@stonelab/physics/stack/pipelines";
import { WORLD_WGSL } from "@stonelab/physics/fire/world-ground";
import type { FireSim } from "@stonelab/physics/fire/sim";
import { FUEL_KINDS, type FuelPiece } from "@stonelab/physics/fire/fuel";
import { gridWgsl } from "@stonelab/physics/grid/grid";
import type { TimestampProfiler } from "webgpu-compute-kit";
import { normalizeMesh, vertexNormals, type Mesh, type SceneObject } from "@stonelab/physics/fire/objects";
import type { FireSolver } from "@stonelab/physics/fire/solver";
import type { HostFrame } from "../host.js";

const COMMON_WGSL = /* wgsl */ `
fn fhash(n: u32) -> f32 {
  var x = n * 747796405u + 2891336453u;
  x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
  return f32((x >> 22u) ^ x) / 4294967295.0;
}
// integer lattice hash (exact: neighbouring cells agree on shared corners; see renderer.ts hash3)
fn h3(p: vec3f) -> f32 {
  let q = bitcast<vec3u>(vec3i(p));
  var h = (q.x * 1597334677u) ^ (q.y * 3812015801u) ^ (q.z * 2798796415u);
  h = (h ^ (h >> 16u)) * 0x45d9f3bu;
  h = (h ^ (h >> 16u)) * 0x45d9f3bu;
  h = h ^ (h >> 16u);
  return f32(h >> 8u) / 16777216.0;
}
fn vnoise3(p: vec3f) -> f32 {
  let i = floor(p); let f = fract(p); let u = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(h3(i), h3(i + vec3f(1, 0, 0)), u.x), mix(h3(i + vec3f(0, 1, 0)), h3(i + vec3f(1, 1, 0)), u.x), u.y),
             mix(mix(h3(i + vec3f(0, 0, 1)), h3(i + vec3f(1, 0, 1)), u.x), mix(h3(i + vec3f(0, 1, 1)), h3(i + vec3f(1, 1, 1)), u.x), u.y), u.z);
}
// the 3D fuel at a world point: (dry kg/m^3, T, water, laid) and (core T, kind, runoff, d)
// (all of these take world positions: the window's volumes start at V.origin)
fn fuelCell(p: vec3f) -> u32 { return cellIndex(clamp(vec3i(floor((p - V.origin.xyz) / V.boxSize.w)), vec3i(0), DIMS - 1)); }
// the bed at a world xz: ground (water, T, load, load when laid), core (core T, runoff, height, kind)
fn bedAt(xz: vec2f) -> vec4f { return textureSampleLevel(bedTex, nearestSamp, clamp((xz - V.origin.xz) / V.boxSize.xz, vec2f(0.0), vec2f(1.0)), 0.0); }
fn coreAt(xz: vec2f) -> vec4f { return textureSampleLevel(coreTex, nearestSamp, clamp((xz - V.origin.xz) / V.boxSize.xz, vec2f(0.0), vec2f(1.0)), 0.0); }
/** Light arriving at a surface point with normal n (radiance per unit albedo). */
fn surfaceLight(p: vec3f, n: vec3f) -> vec3f {
  let uvw = clamp((p - V.origin.xyz) / V.boxSize.xyz, vec3f(0.0), vec3f(1.0));
  let fire = textureSampleLevel(fluenceTex, linSamp, uvw, 0.0).rgb * V.smoke.z * 0.5;
  let sh = textureSampleLevel(lightTex, linSamp, uvw, 0.0).r;
  let sun = V.sunColor.rgb * V.sunDir.w * max(dot(n, normalize(V.sunDir.xyz)), 0.0) * sh * 3.14159;
  let sky = (V.skyZenith.rgb * 2.0) * 3.14159 * (0.6 + 0.4 * n.y);
  return (fire + sun + sky) * 0.31831;
}
/** Burnt fuel's look, from its history (the hottest it has been) and how much of it is gone:
 * scorched (dried in the heat) toward scorched, charred black once it has burnt, then a
 * white-grey ash coat as it is consumed -- and glowing through the cracks while it is hot. Fuel
 * that has burnt stays burnt: it never goes back to green when the flames pass. */
fn burnt(albedo: vec3f, scorched: vec3f, T: f32, peak: f32, gone: f32, crack: f32, light: vec3f) -> vec3f {
  let hot = max(peak, T);
  var col = mix(albedo, scorched, smoothstep(380.0, 470.0, hot));
  let charred = smoothstep(520.0, 720.0, hot);
  col = mix(col, vec3f(0.02, 0.018, 0.016), charred);
  let ash = charred * smoothstep(0.2, 0.7, gone) * (1.0 - 0.7 * crack * smoothstep(700.0, 1000.0, T));
  col = mix(col, vec3f(0.46, 0.45, 0.43), ash);
  let glow = blackbody(max(T, 600.0)) * smoothstep(720.0, 1100.0, T) * V.emit.x * 0.25 * crack;
  return col * light + glow;
}
`;

const BINDINGS_WGSL = (view: string, lut: string, grid: string) => /* wgsl */ `
${view}${lut}${grid}
@group(0) @binding(0) var<uniform> V: View;
@group(0) @binding(1) var<uniform> lutInfo: Lut;
@group(0) @binding(2) var<storage, read> lut: array<vec4f>;
@group(0) @binding(3) var bedTex: texture_2d<f32>;
@group(0) @binding(4) var coreTex: texture_2d<f32>;
@group(0) @binding(5) var fluenceTex: texture_3d<f32>;
@group(0) @binding(6) var lightTex: texture_3d<f32>;
@group(0) @binding(7) var linSamp: sampler;
@group(0) @binding(8) var nearestSamp: sampler;
@group(0) @binding(9) var<uniform> D: Draw;
@group(0) @binding(10) var<storage, read> fuel: array<vec4f>;
@group(0) @binding(11) var<storage, read> fuelX: array<vec4f>;
// the world's ground beyond the window (world-ground.ts)
@group(0) @binding(13) var<uniform> beds: Beds;
@group(0) @binding(14) var<storage, read> world: array<vec4f>;
${WORLD_WGSL}
struct Draw { viewProj: mat4x4f, a: vec4f } // grass count, wind x, wind z, time
`;

/** Grass rings (world-anchored, around the camera): tufts per side and spacing (m). */
const GRASS_NEAR_N = 200, GRASS_NEAR_CELL = 0.07, GRASS_FAR_N = 300, GRASS_FAR_CELL = 0.3;
const GRASS_TUFTS = GRASS_NEAR_N ** 2 + GRASS_FAR_N ** 2;

function grassSource(view: string, lut: string, grid: string): string {
  return `${BINDINGS_WGSL(view, lut, grid)}${COMMON_WGSL}
struct Out { @builtin(position) pos: vec4f, @location(0) color: vec3f }
const SEGMENTS = 4u;
const PER_TUFT = 5u;
const NEAR_N = ${GRASS_NEAR_N}u;
const NEAR_CELL = ${GRASS_NEAR_CELL};
const NEAR_R = ${GRASS_NEAR_N * GRASS_NEAR_CELL * 0.5};
const FAR_N = ${GRASS_FAR_N}u;
const FAR_CELL = ${GRASS_FAR_CELL};
const FAR_R = ${GRASS_FAR_N * GRASS_FAR_CELL * 0.5};
fn curlOf(species: u32, stalk: bool) -> f32 { var c = 0.6; if (species == 1u || species == 3u) { c = 0.3; } if (species == 2u) { c = 0.5; } if (stalk) { c = 0.1; } return c; }
fn widthProfile(species: u32, stalk: bool, v: f32) -> f32 {
  var wp = 1.0 - smoothstep(0.45, 1.0, v);
  if (species == 2u) { wp = max(0.12, pow(sin(v * 3.14159), 0.7)); }
  if (stalk) { wp = select(1.0, 1.0 + 3.0 * sin((v - 0.72) / 0.28 * 3.14159), v >= 0.72); }
  return wp * mix(0.7, 1.0, smoothstep(0.0, 0.12, v));
}
fn bez(p0: vec3f, p1: vec3f, p2: vec3f, p3: vec3f, t: f32) -> vec3f {
  let s = 1.0 - t;
  return s * s * s * p0 + 3.0 * s * s * t * p1 + 3.0 * s * t * t * p2 + t * t * t * p3;
}
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> Out {
  var o: Out;
  o.pos = vec4f(2.0, 2.0, 2.0, 1.0);
  // Tufts on world-anchored jittered grids around the camera: a dense near ring and a sparse
  // far one, cross-faded -- the same blades wherever the window is. Each blade's state comes
  // from the window's fuel inside it, and from the scene's beds and the ground memory outside.
  let tuft = ii / PER_TUFT;
  let k = ii % PER_TUFT;
  let far = tuft >= NEAR_N * NEAR_N;
  let side = select(NEAR_N, FAR_N, far);
  let t = select(tuft, tuft - NEAR_N * NEAR_N, far);
  let cs = select(NEAR_CELL, FAR_CELL, far);
  let wc = floor(V.eye.xz / cs) - f32(side / 2u) + vec2f(f32(t % side), f32(t / side));
  let seed = (u32(i32(wc.x) + 100000) * 73856093u) ^ (u32(i32(wc.y) + 100000) * 19349663u) ^ select(0u, 83492791u, far);
  let crown = (wc + vec2f(fhash(seed * 2u + 1u), fhash(seed * 2u + 7919u))) * cs;
  let dist = distance(crown, V.eye.xz);
  let fadeR = smoothstep(NEAR_R * 0.75, NEAR_R, dist);
  if ((!far && fhash(seed * 3u + 11u) < fadeR) || (far && (fhash(seed * 3u + 11u) >= fadeR || dist > FAR_R))) { return o; }
  let bs = seed * 8u + k;
  let fanAng = (f32(k) + fhash(bs * 3u + 1u) * 0.8) / f32(PER_TUFT) * 6.2831853 + fhash(seed * 5u + 2u) * 6.2831853;
  let fan = vec2f(cos(fanAng), sin(fanAng));
  let xz = crown + fan * (0.006 + 0.012 * fhash(bs * 7u + 3u));
  let rel = (xz - V.origin.xz) / V.boxSize.xz;
  var left = 1.0;
  var T = 300.0;
  var peak = 300.0;
  var top = 0.0;
  var wetF = 0.0;
  if (all(rel >= vec2f(0.0)) && all(rel < vec2f(1.0))) {
    // inside the window: the floor cell's fuel (under a tree too: the column above may be wood)
    let cell = fuelCell(vec3f(xz.x, 0.5 * V.boxSize.w, xz.y));
    if (u32(fuelX[cell].y + 0.5) != ${FUEL_KINDS.grass.index}u) { return o; }
    let fc = fuel[cell];
    if (fc.w <= 0.0) { return o; }
    peak = fuelX[cell].z;
    left = clamp(fc.x / fc.w, 0.0, 1.0);
    T = fc.y;
    wetF = clamp((fc.z / max(fc.x, 1e-3) - 0.15) * 1.5, 0.0, 0.6);
    // the bed's height: up through the grass cells above this one
    top = 1.0;
    for (var j = 1; j < 8; j = j + 1) {
      let cj = cell + u32(j) * NX;
      if (cj >= CELLS || u32(fuelX[cj].y + 0.5) != ${FUEL_KINDS.grass.index}u || fuel[cj].w <= 0.0) { break; }
      top = top + clamp(fuel[cj].w / max(fc.w, 1e-6), 0.0, 1.0);
    }
    top = top * V.boxSize.w * 0.9;
  } else {
    // beyond the window: the scene's grass where it was laid, as the fire left it
    let bed = worldBed(xz);
    if (u32(bed.x + 0.5) != ${FUEL_KINDS.grass.index}u) { return o; }
    let m = worldAt(xz);
    left = 1.0 - m.x * m.w;
    peak = select(300.0, 300.0 + 500.0 * m.y, m.w > 0.5);
    wetF = m.z * m.w * 0.6;
    top = bed.y * 0.9;
  }
  // burnt grass: a short ash stubble that thins out as the bed is consumed
  let keep = select(0.04, 0.08 + 0.35 * fhash(bs * 43u + 7u), peak > 650.0);
  if (left < keep) { return o; }
  let r1 = fhash(bs * 11u + 1u); let r2 = fhash(bs * 13u + 2u); let r3 = fhash(bs * 17u + 3u);
  let r5 = fhash(bs * 19u + 5u); let r6 = fhash(bs * 23u + 6u);
  // species from the tuft (a clump is mostly one kind): 0 grass, 1 broad, 3 fine, 2 low and leafy
  let sp = select(fhash(seed * 29u + 9u), fhash(bs * 31u + 4u), fhash(bs * 37u + 8u) < 0.2);
  var species = 0u;
  if (sp >= 0.92) { species = 2u; } else if (sp >= 0.66) { species = 3u; } else if (sp >= 0.42) { species = 1u; }
  let stalk = species == 0u && r5 < 0.04;
  var wBase = 0.014; var hMul = 1.0;
  if (species == 1u) { wBase = 0.03; hMul = 0.8; }
  if (species == 3u) { wBase = 0.011; hMul = 0.42; }
  if (species == 2u) { wBase = 0.035; hMul = 0.25; }
  if (stalk) { wBase = 0.004; hMul = 1.3; }
  let h = top * hMul * (0.8 + 0.4 * r1) * (0.25 + 0.75 * left);
  // far blades stand in for more of them: wider
  let w0 = wBase * (0.8 + 0.4 * r2) * 0.5 * select(1.0, sqrt(FAR_CELL / NEAR_CELL), far);
  let dry = r3 < 0.3;
  var lean = 0.15 + 0.5 * r5;
  if (species == 2u) { lean = 0.55 + 0.3 * r5; }
  if (species == 3u) { lean = 0.1 + 0.3 * r5; }
  if (dry) { lean = 0.6 + 0.3 * r5; }
  if (stalk) { lean = lean * 0.4; }
  var stiff = 1.0;
  if (stalk) { stiff = 0.6; } else if (species == 2u) { stiff = 0.3; } else if (species == 1u) { stiff = 0.8; }
  // the breeze (the solver's wind) and a gust that rolls across the field
  let gust = vnoise3(vec3f(xz * 0.6 - vec2f(D.a.y, D.a.z) * D.a.w * 0.5, D.a.w * 0.3)) - 0.35;
  let bob = sin(D.a.w * 2.6 + r6 * 6.2831853 + dot(xz, vec2f(D.a.y, D.a.z)) * 0.8) * 0.05;
  var lat = fan * (lean + bob * stiff) * h + vec2f(D.a.y, D.a.z) * (0.06 + 0.08 * gust) * h * stiff;
  let L = length(lat);
  if (L > 0.92 * h) { lat = lat * (0.92 * h / L); }
  // Loom's ctrlOf: the blade as a cubic Bezier from its root
  let curl = curlOf(species, stalk);
  let root = vec3f(xz.x, 0.0, xz.y);
  let lat3 = vec3f(lat.x, 0.0, lat.y);
  let tipY = sqrt(max(h * h - dot(lat, lat), 0.0)) * (1.0 - 0.3 * curl);
  let P1 = root + vec3f(0.0, h * 0.33, 0.0) + lat3 * 0.03;
  let P2 = root + vec3f(0.0, h * 0.72, 0.0) + lat3 * (0.5 + 0.35 * curl);
  let P3 = root + vec3f(0.0, tipY, 0.0) + lat3;
  // vertex: segment, side
  let tri = array<vec2u, 6>(vec2u(0u, 0u), vec2u(0u, 1u), vec2u(1u, 0u), vec2u(1u, 0u), vec2u(0u, 1u), vec2u(1u, 1u))[vi % 6u];
  let seg = vi / 6u + tri.x;
  let v = f32(seg) / f32(SEGMENTS);
  let c = bez(root, P1, P2, P3, v);
  let tangent = normalize(bez(root, P1, P2, P3, min(v + 0.02, 1.0)) - bez(root, P1, P2, P3, max(v - 0.02, 0.0)));
  let twist = (r2 - 0.5) * select(1.4, 0.4, species == 2u) * v;
  let across0 = normalize(vec3f(-fan.y, 0.0, fan.x));
  let across = normalize(across0 * cos(twist) + cross(tangent, across0) * sin(twist));
  let w = w0 * widthProfile(species, stalk, v) * select(-0.5, 0.5, tri.y == 1u);
  let p = c + across * w;
  o.pos = D.viewProj * vec4f(p, 1.0);
  let n = normalize(cross(across, tangent) + vec3f(0.0, 0.3, 0.0));
  // cured grass: straw with a little of the summer's green left at the base, tints per tuft
  let tint = mix(vec3f(1.0), vec3f(1.15, 1.05, 0.7), fhash(tuft * 41u) - 0.3) * (0.85 + 0.3 * r6);
  var alb = mix(vec3f(0.3, 0.3, 0.13), vec3f(0.52, 0.44, 0.2), pow(v, 0.7)) * tint;
  if (dry) { alb = mix(alb, vec3f(0.5, 0.4, 0.16) * (0.6 + 0.4 * v), 0.85); }
  if (stalk && v > 0.72) { alb = vec3f(0.6, 0.52, 0.3) * (0.8 + 0.4 * r3); }
  o.color = burnt(alb * (1.0 - wetF), vec3f(0.3, 0.22, 0.1), T + 120.0 * v, peak, 1.0 - left, 1.0, surfaceLight(p, n));
  return o;
}
@fragment fn fs(in: Out) -> @location(0) vec4f { return vec4f(in.color, 1.0); }`;
}

function logSource(view: string, lut: string, grid: string): string {
  return `${BINDINGS_WGSL(view, lut, grid)}${COMMON_WGSL}
struct Piece { a: vec4f, b: vec4f } // centre xyz, angle | tilt, length, radius, refLoad
@group(0) @binding(12) var<storage, read> pieces: array<Piece>;
struct Out {
  @builtin(position) pos: vec4f,
  @location(0) light: vec3f,
  @location(1) local: vec3f,        // angle, along, piece
  @location(2) world: vec3f,
  @location(3) state: vec3f,        // T now, hottest T, fraction gone
  @location(4) cap: vec2f,          // 1 on an end cap, radial position there (0 centre, 1 rim)
  @location(5) @interpolate(flat) radius: f32,
}
const SIDES = 10u;
/** Vertices per piece: the tube (SIDES quads), then two caps (SIDES triangles each). */
const VERTS = 12u * SIDES;
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> Out {
  var o: Out;
  o.pos = vec4f(2.0, 2.0, 2.0, 1.0);
  let pc = pieces[ii];
  let dir = vec3f(cos(pc.a.w) * cos(pc.b.x), sin(pc.b.x), sin(pc.a.w) * cos(pc.b.x));
  let up = normalize(cross(dir, vec3f(0.0, 1.0, 0.0)) + vec3f(1e-4));
  let s2 = cross(dir, up);
  // which end this vertex belongs to, and where around the circumference
  let isCap = vi >= 6u * SIDES;
  var end = 0u;
  var k = 0u;
  var rim = 1.0;
  if (!isCap) {
    let tri = array<vec2u, 6>(vec2u(0u, 0u), vec2u(1u, 0u), vec2u(0u, 1u), vec2u(0u, 1u), vec2u(1u, 0u), vec2u(1u, 1u))[vi % 6u];
    end = tri.y;
    k = vi / 6u + tri.x;
  } else {
    let c = vi - 6u * SIDES;
    end = c / (3u * SIDES);
    let corner = c % 3u;
    // wind the fan so both caps face outward
    let t = (c % (3u * SIDES)) / 3u;
    k = select(t + 1u, t, (corner == 1u) == (end == 1u));
    rim = select(1.0, 0.0, corner == 0u);
  }
  // each end reads the fuel in its own cell -- a branch burns along its length
  let along0 = select(-0.5, 0.5, end == 1u) * pc.b.y;
  let axis = pc.a.xyz + dir * along0;
  let ci = fuelCell(axis);
  let f = fuel[ci];
  // the surface: a log burns from the outside in (its skin cells go first)
  let si = fuelCell(axis + up * pc.b.z * 1.2);
  let fs = fuel[si];
  let skin = fs.w > 1e-3 && pc.b.z > 0.5 * V.boxSize.w;
  var left = clamp(f.x / max(f.w, 1e-6), 0.0, 1.0);
  if (skin) { left = min(left, clamp(fs.x / fs.w + 0.3, 0.0, 1.0)); }
  // nothing left at either end (burnt out, or not landed yet): the whole piece goes. Nothing left
  // at this end only: it tapers to a point there (a vertex parked off-screen would leave its
  // triangles clipped, not culled -- slivers across the screen)
  let fo = fuel[fuelCell(pc.a.xyz - dir * along0)];
  let goneHere = left < 0.03 || f.w <= 0.0;
  if (goneHere && (fo.w <= 0.0 || fo.x / max(fo.w, 1e-6) < 0.03)) { return o; }
  if (goneHere) { left = 0.0; }
  let r = pc.b.z * sqrt(left);
  let along = along0 * (0.6 + 0.4 * left);
  let ang = (f32(k % SIDES) / f32(SIDES)) * 6.2831;
  let radial = up * cos(ang) + s2 * sin(ang);
  // a log on the ground settles as it thins; a branch in the air stays on its axis
  let settle = select(0.0, pc.b.z - r, pc.a.y < 2.0 * pc.b.z + 0.05);
  let p = pc.a.xyz - vec3f(0.0, settle, 0.0) + dir * along + radial * r * rim;
  o.pos = D.viewProj * vec4f(p, 1.0);
  let n = select(radial, dir * select(-1.0, 1.0, end == 1u), isCap);
  o.light = surfaceLight(p, n);
  o.local = vec3f(ang, along, f32(ii));
  o.world = p;
  let T = max(f.y, select(0.0, fs.y, skin));
  let peak = max(fuelX[ci].z, select(0.0, fuelX[si].z, skin));
  o.state = vec3f(T, peak, 1.0 - left);
  o.cap = vec2f(select(0.0, 1.0, isCap), rim);
  o.radius = pc.b.z;
  return o;
}
@fragment fn fs(in: Out) -> @location(0) vec4f {
  let T = in.state.x;
  let peak = in.state.y;
  let gone = in.state.z;
  let crack = smoothstep(0.55, 0.8, vnoise3(in.world * 40.0)) * (0.5 + 0.5 * vnoise3(vec3f(in.world.xz * 6.0, V.eye.w)));
  let thick = in.radius > 0.03;
  if (in.cap.x < 0.5) {
    // bark
    let grain = vnoise3(vec3f(in.local.x * 3.0, in.local.y * 30.0, in.local.z));
    let bark = select(vec3f(0.42, 0.31, 0.19), vec3f(0.23, 0.18, 0.13), thick) * (0.75 + 0.5 * grain);
    return vec4f(burnt(bark, bark * 0.6, T, peak, gone, crack, in.light), 1.0);
  }
  // end grain: growth rings, pale sapwood, a bark rim; charring eats in from the rim as it
  // burns, with a glowing char front while it is hot
  let rr = in.cap.y;
  let wob = vnoise3(vec3f(in.world * 9.0)) * 0.08;
  let rings = 0.5 + 0.5 * sin((rr + wob) * in.radius * 1200.0);
  var wood = mix(vec3f(0.55, 0.4, 0.24), vec3f(0.72, 0.58, 0.38), smoothstep(0.55, 0.85, rr));
  wood = wood * (0.82 + 0.18 * rings);
  wood = mix(wood, select(vec3f(0.42, 0.31, 0.19), vec3f(0.23, 0.18, 0.13), thick), smoothstep(0.88, 0.95, rr));
  let charred = smoothstep(520.0, 720.0, max(peak, T));
  // exposed end grain chars almost at once: the face goes black from the rim in; only the heart
  // stays a scorched brown a while (darkened), then the char front reaches the middle as it burns
  let front = 1.0 - charred * (0.65 + 0.35 * smoothstep(0.0, 0.3, gone)) - wob;
  let inChar = smoothstep(front - 0.03, front + 0.03, rr);
  wood = mix(wood, vec3f(0.12, 0.06, 0.03), smoothstep(380.0, 600.0, max(peak, T)) * 0.85);
  var col = mix(wood, vec3f(0.02, 0.018, 0.016), inChar);
  // an end that has burnt a while: grey ash over the char
  col = mix(col, vec3f(0.46, 0.45, 0.43), inChar * smoothstep(0.25, 0.75, gone) * (1.0 - crack));
  var out = col * in.light;
  // the char front glows (and the whole charred face, cracked, when very hot)
  let band = exp(-pow((rr - front) / 0.06, 2.0));
  let hot = smoothstep(720.0, 1100.0, T) * V.emit.x * 0.3;
  out = out + blackbody(max(T, 600.0)) * hot * (band + 0.6 * inChar * crack);
  return vec4f(out, 1.0);
}`;
}

function leafSource(view: string, lut: string, grid: string): string {
  return `${BINDINGS_WGSL(view, lut, grid)}${COMMON_WGSL}
@group(0) @binding(12) var<storage, read> leaves: array<vec4f>;
struct Out { @builtin(position) pos: vec4f, @location(0) uv: vec2f, @location(1) light: vec3f, @location(2) back: vec3f, @location(3) @interpolate(flat) state: vec4f }
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> Out {
  var o: Out;
  o.pos = vec4f(2.0, 2.0, 2.0, 1.0);
  let a = leaves[2u * ii];
  let b = leaves[2u * ii + 1u];
  let ci = fuelCell(a.xyz);
  let f = fuel[ci];
  let peak = fuelX[ci].z;
  // leaves are the finest fuel in their cell and burn first: this one is gone once the cell has
  // lost its share (b.w: the cell's leaf fraction of its mass), in hashed order
  let burnt = 1.0 - clamp(f.x / max(f.w, 1e-6), 0.0, 1.0);
  if (f.w <= 0.0 || burnt > b.w * (0.15 + 0.85 * b.z)) { return o; }
  // a leaf that has flared (charred through) is ash once it cools off its peak, and falls
  let flared = peak > 620.0 + 200.0 * b.z;
  let ash = select(0.0, smoothstep(40.0, 180.0, peak - f.y), flared);
  if (ash > 0.85 + 0.15 * fhash(ii * 7u + 3u)) { return o; }
  let corner = array<vec2f, 6>(vec2f(-1.0, 0.0), vec2f(1.0, 0.0), vec2f(-1.0, 1.0), vec2f(-1.0, 1.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0))[vi];
  // the leaf's frame: hanging out from its twig (yaw), tipped (pitch)
  let along = vec3f(cos(b.x) * cos(b.y), sin(b.y) - 0.6, sin(b.x) * cos(b.y));
  let t = normalize(along);
  let side = normalize(cross(t, vec3f(0.0, 1.0, 0.0)) + vec3f(1e-4));
  let n = normalize(cross(side, t));
  let size = a.w;
  let p = a.xyz + side * corner.x * size * 0.32 + t * corner.y * size;
  o.pos = D.viewProj * vec4f(p, 1.0);
  o.uv = corner;
  // two-sided: light the face that looks at the camera
  let nv = select(-n, n, dot(n, V.eye.xyz - p) > 0.0);
  o.light = surfaceLight(p, nv);
  o.back = surfaceLight(p, -nv);
  o.state = vec4f(f.y, b.z, peak, ash);
  return o;
}
@fragment fn fs(in: Out) -> @location(0) vec4f {
  // an oak leaf: lobed, narrowing to the stalk
  let v = in.uv.y;
  let lobes = 0.78 + 0.22 * cos(v * 6.2831 * 2.5);
  let halfW = sin(clamp(v, 0.0, 1.0) * 3.14159) * lobes * mix(0.55, 1.0, smoothstep(0.0, 0.5, v));
  if (abs(in.uv.x) > halfW || v < 0.04) { discard; }
  let T = in.state.x;
  let peak = max(in.state.z, T);
  // live green, varied leaf to leaf; scorched (dried in the heat) to brown, which stays
  let green = mix(vec3f(0.06, 0.12, 0.025), vec3f(0.14, 0.2, 0.04), in.state.y);
  let scorch = smoothstep(340.0, 430.0, peak);
  var alb = mix(green, vec3f(0.36, 0.22, 0.08), scorch);
  let vein = 1.0 - 0.25 * smoothstep(0.08, 0.0, abs(in.uv.x));
  alb = alb * vein;
  // sunlight through the leaf (thin, translucent): what lights the far side shows through
  var col = alb * in.light + alb * vec3f(1.2, 1.5, 0.6) * in.back * 0.4 * (1.0 - scorch);
  // charred black, then grey ash as it cools (curling to nothing at the edges)
  let charred = smoothstep(480.0, 650.0, peak);
  col = mix(col, in.light * 0.03, charred);
  col = mix(col, in.light * 0.42, in.state.w);
  if (in.state.w > 0.0 && abs(in.uv.x) > halfW * (1.0 - 0.6 * in.state.w)) { discard; }
  // glowing while it burns, brightest at the edges where it burns through
  let edge = smoothstep(0.5, 1.0, abs(in.uv.x) / max(halfW, 1e-3));
  col = col + blackbody(max(T, 600.0)) * smoothstep(650.0, 1000.0, T) * V.emit.x * 0.25 * (0.4 + 0.6 * edge);
  return vec4f(col, 1.0);
}`;
}

function objectSource(view: string, lut: string, grid: string): string {
  return `${BINDINGS_WGSL(view, lut, grid)}${COMMON_WGSL}
struct ObjDraw { model: mat4x4f, info: vec4f } // mode (0 solid, 1 burning, 2 wood), size, burn T, -
@group(1) @binding(0) var<uniform> Ob: ObjDraw;
struct Out { @builtin(position) pos: vec4f, @location(0) world: vec3f, @location(1) n: vec3f, @location(2) local: vec3f }
@vertex fn vs(@location(0) p: vec3f, @location(1) nrm: vec3f) -> Out {
  var o: Out;
  let w = Ob.model * vec4f(p, 1.0);
  o.pos = D.viewProj * w;
  o.world = w.xyz;
  o.n = normalize((Ob.model * vec4f(nrm, 0.0)).xyz);
  o.local = p;
  return o;
}
@fragment fn fs(in: Out, @builtin(front_facing) front: bool) -> @location(0) vec4f {
  var n = normalize(in.n);
  if (!front) { n = -n; }
  let light = surfaceLight(in.world + n * 0.02, n);
  let mode = u32(Ob.info.x + 0.5);
  let crack = smoothstep(0.55, 0.8, vnoise3(in.world * 40.0)) * (0.5 + 0.5 * vnoise3(vec3f(in.world.xz * 6.0, V.eye.w)));
  if (mode == 0u) {
    // stone
    let stone = vec3f(0.36, 0.34, 0.31) * (0.75 + 0.35 * vnoise3(in.world * 9.0) + 0.15 * vnoise3(in.world * 40.0));
    return vec4f(stone * light, 1.0);
  }
  if (mode == 1u) {
    // a burning surface: charred, glowing through cracks that flicker
    let flick = 0.55 + 0.45 * vnoise3(vec3f(in.world * 5.0) + vec3f(0.0, -V.eye.w * 2.0, 0.0));
    let glow = blackbody(max(Ob.info.z * 0.8, 600.0)) * V.emit.x * 0.3 * (0.25 + crack) * flick;
    return vec4f(vec3f(0.03, 0.025, 0.02) * light + glow, 1.0);
  }
  // wood: the fuel just inside the surface says what is left of it, and how hot it has been
  let inside = in.world - n * 0.6 * V.boxSize.w;
  let ci = fuelCell(inside);
  let f = fuel[ci];
  let left = clamp(f.x / max(f.w, 1e-6), 0.0, 1.0);
  if (f.w <= 0.0 || left < 0.06 + 0.25 * vnoise3(in.world * 18.0)) { discard; }
  let grain = vnoise3(vec3f(in.local.x * 4.0, in.local.y * 60.0, in.local.z * 4.0));
  let wood = vec3f(0.55, 0.38, 0.22) * (0.8 + 0.35 * grain);
  return vec4f(burnt(wood, wood * 0.55, f.y, fuelX[ci].z, 1.0 - left, crack, light), 1.0);
}`;
}

export class FuelRenderer {
  color!: GPUTexture;
  depth!: GPUTexture;
  colorView!: GPUTextureView;
  depthView!: GPUTextureView;
  private width = 0;
  private height = 0;
  private readonly grass: GPURenderPipeline;
  private readonly logs: GPURenderPipeline;
  private readonly leafPipe: GPURenderPipeline;
  private readonly objPipe: GPURenderPipeline;
  private readonly objLayout: GPUBindGroupLayout;
  private readonly meshBuffers = new Map<Mesh, { vb: GPUBuffer; ib: GPUBuffer; count: number }>();
  private readonly objDraws = new Map<SceneObject, { ub: GPUBuffer; group: GPUBindGroup }>();
  private readonly layout: GPUBindGroupLayout;
  private leafBuffer: GPUBuffer | null = null;
  private leafCount = 0;
  private leafData: Float32Array<ArrayBuffer> | null = null;
  private readonly drawUniform: GPUBuffer;
  private pieceBuffer: GPUBuffer;
  private pieceCapacity = 256;
  private pieceCount = 0;
  private pieceKey = "";
  private groups: { grass: GPUBindGroup; logs: GPUBindGroup; leaves: GPUBindGroup | null } | null = null;
  private readonly grassCount: number;
  private readonly nearest: GPUSampler;

  private readonly solver: FireSolver;
  constructor(
    private readonly device: GPUDevice,
    private readonly sim: FireSim,
    private readonly shared: { view: GPUBuffer; lutInfo: GPUBuffer; lut: GPUBuffer; bed: GPUTextureView; core: GPUTextureView; fluence: GPUTextureView; light: GPUTextureView; sampler: GPUSampler; beds: GPUBuffer },
    private readonly viewWgsl: string,
    private readonly lutWgsl: string,
  ) {
    const solver = (this.solver = sim.solver);
    const size = solver.grid.size;
    // blades (in tufts of 5)
    // the world-anchored grass rings around the camera, 5 blades a tuft
    this.grassCount = GRASS_TUFTS * 5;
    void size;
    this.nearest = device.createSampler({ magFilter: "nearest", minFilter: "nearest" });
    this.drawUniform = device.createBuffer({ size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: "fuel draw" });
    this.pieceBuffer = device.createBuffer({ size: this.pieceCapacity * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label: "fuel pieces" });
    // one explicit layout for all three (auto layout drops whatever a shader doesn't read)
    const V = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
    const buf = (type: GPUBufferBindingType) => ({ visibility: V, buffer: { type } });
    this.layout = device.createBindGroupLayout({
      label: "fuel render",
      entries: [
        buf("uniform"), buf("uniform"), buf("read-only-storage"),
        { visibility: V, texture: { sampleType: "float" } }, { visibility: V, texture: { sampleType: "float" } },
        { visibility: V, texture: { sampleType: "float", viewDimension: "3d" } }, { visibility: V, texture: { sampleType: "float", viewDimension: "3d" } },
        { visibility: V, sampler: { type: "filtering" } }, { visibility: V, sampler: { type: "filtering" } },
        buf("uniform"), buf("read-only-storage"), buf("read-only-storage"), buf("read-only-storage"),
        buf("uniform"), buf("read-only-storage"),
      ].map((e, binding) => ({ binding, ...e }) as GPUBindGroupLayoutEntry),
    });
    this.objLayout = device.createBindGroupLayout({ label: "fuel object", entries: [{ binding: 0, visibility: V, buffer: { type: "uniform" } }] });
    const own = this.pipelinesFor({ color: "rgba16float", depth: "depth32float", samples: 1, reversedZ: false });
    this.grass = own.grass;
    this.logs = own.logs;
    this.leafPipe = own.leaves;
    this.objPipe = own.objects;
  }

  private readonly targetPipes = new Map<string, Record<"grass" | "logs" | "leaves" | "objects", GPURenderPipeline>>();
  /** The pipelines for a render target: the renderer's own (rgba16float + depth32float), or a
   * host's frame (its formats, MSAA, depth convention). Shared across renderers of a grid. */
  private pipelinesFor(t: { color: GPUTextureFormat; depth: GPUTextureFormat; samples: number; reversedZ: boolean }): Record<"grass" | "logs" | "leaves" | "objects", GPURenderPipeline> {
    const key = `${t.color}|${t.depth}|${t.samples}|${t.reversedZ}`;
    let p = this.targetPipes.get(key);
    if (p) return p;
    const device = this.device;
    const layout = device.createPipelineLayout({ bindGroupLayouts: [this.layout] });
    const depthStencil: GPUDepthStencilState = { format: t.depth, depthWriteEnabled: true, depthCompare: t.reversedZ ? "greater" : "less" };
    const multisample = { count: t.samples };
    // (shared across renderers of the same grid: a window move reuses them; bind group layouts
    // from equal descriptors are interchangeable)
    const pipe = (code: string, label: string) => renderPipeline(device, `${code}|${key}`, () => {
      const module = device.createShaderModule({ code, label });
      return device.createRenderPipeline({
        label,
        layout,
        vertex: { module, entryPoint: "vs" },
        fragment: { module, entryPoint: "fs", targets: [{ format: t.color }] },
        primitive: { topology: "triangle-list", cullMode: "none" },
        depthStencil,
        multisample,
      });
    });
    const grid = gridWgsl(this.solver.grid);
    const objCode = objectSource(this.viewWgsl, this.lutWgsl, grid);
    p = {
      grass: pipe(grassSource(this.viewWgsl, this.lutWgsl, grid), "fuel grass"),
      logs: pipe(logSource(this.viewWgsl, this.lutWgsl, grid), "fuel logs"),
      leaves: pipe(leafSource(this.viewWgsl, this.lutWgsl, grid), "fuel leaves"),
      objects: renderPipeline(device, `${objCode}|${key}`, () => device.createRenderPipeline({
        label: "fuel objects",
        layout: device.createPipelineLayout({ bindGroupLayouts: [this.layout, this.objLayout] }),
        vertex: { module: device.createShaderModule({ code: objCode, label: "fuel objects" }), entryPoint: "vs", buffers: [{ arrayStride: 24, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }, { shaderLocation: 1, offset: 12, format: "float32x3" }] }] },
        fragment: { module: device.createShaderModule({ code: objCode, label: "fuel objects" }), entryPoint: "fs", targets: [{ format: t.color }] },
        primitive: { topology: "triangle-list", cullMode: "none" },
        depthStencil,
        multisample,
      })),
    };
    this.targetPipes.set(key, p);
    return p;
  }

  static sources(viewWgsl: string, lutWgsl: string, grid: string): [string, string][] {
    return [["fuel grass", grassSource(viewWgsl, lutWgsl, grid)], ["fuel logs", logSource(viewWgsl, lutWgsl, grid)], ["fuel leaves", leafSource(viewWgsl, lutWgsl, grid)], ["fuel objects", objectSource(viewWgsl, lutWgsl, grid)]];
  }

  private meshBuffer(mesh: Mesh): { vb: GPUBuffer; ib: GPUBuffer; count: number } {
    let m = this.meshBuffers.get(mesh);
    if (m) return m;
    const nm = normalizeMesh(mesh), nrm = vertexNormals(nm);
    const v = new Float32Array((nm.positions.length / 3) * 6);
    for (let i = 0; i < nm.positions.length / 3; i++) v.set([nm.positions[i * 3]!, nm.positions[i * 3 + 1]!, nm.positions[i * 3 + 2]!, nrm[i * 3]!, nrm[i * 3 + 1]!, nrm[i * 3 + 2]!], i * 6);
    const vb = this.device.createBuffer({ size: Math.max(v.byteLength, 16), usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST, label: "object vertices" });
    this.device.queue.writeBuffer(vb, 0, v);
    const ib = this.device.createBuffer({ size: Math.max(nm.indices.byteLength, 16), usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST, label: "object indices" });
    this.device.queue.writeBuffer(ib, 0, new Uint32Array(nm.indices));
    this.meshBuffers.set(mesh, (m = { vb, ib, count: nm.indices.length }));
    return m;
  }

  private uploadLeaves(): void {
    const data = this.solver.leaves;
    if (data === this.leafData) return;
    this.leafData = data;
    this.leafCount = data.length / 8;
    this.leafBuffer?.destroy();
    this.leafBuffer = null;
    if (this.leafCount > 0) {
      this.leafBuffer = this.device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label: "fuel leaves" });
      this.device.queue.writeBuffer(this.leafBuffer, 0, data);
    }
    this.groups = null;
  }

  private resize(width: number, height: number): void {
    if (width === this.width && height === this.height) return;
    this.width = width;
    this.height = height;
    this.color?.destroy();
    this.depth?.destroy();
    this.color = this.device.createTexture({ size: [width, height], format: "rgba16float", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING, label: "fuel colour" });
    this.depth = this.device.createTexture({ size: [width, height], format: "depth32float", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING, label: "fuel depth" });
    this.colorView = this.color.createView();
    this.depthView = this.depth.createView();
  }

  private uploadPieces(): void {
    const pieces: FuelPiece[] = this.solver.pieces;
    const f = this.frame;
    const key = `${pieces.length}:${pieces[pieces.length - 1]?.center.join(",") ?? ""}:${f.join(",")}`;
    if (key === this.pieceKey) return;
    this.pieceKey = key;
    if (pieces.length > this.pieceCapacity) {
      while (this.pieceCapacity < pieces.length) this.pieceCapacity *= 2;
      this.pieceBuffer.destroy();
      this.pieceBuffer = this.device.createBuffer({ size: this.pieceCapacity * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label: "fuel pieces" });
      this.groups = null;
    }
    const d = new Float32Array(Math.max(1, pieces.length) * 8);
    // (in the render frame: world - frame, so a host's far-from-origin world stays in f32 range)
    pieces.forEach((p, i) => d.set([p.center[0] - f[0]!, p.center[1] - f[1]!, p.center[2] - f[2]!, p.angle, p.tilt, p.length, p.radius, p.refLoad], i * 8));
    this.device.queue.writeBuffer(this.pieceBuffer, 0, d);
    this.pieceCount = pieces.length;
  }

  /** Where the render frame's origin is in the world (m): pieces and objects are drawn at
   * world - frame. The standalone app draws in the world's own frame. */
  private frame: readonly number[] = [0, 0, 0];

  /** Draws the fuel into its own colour + depth targets (cleared: alpha 0 where there is none). */
  encode(encoder: GPUCommandEncoder, width: number, height: number, viewProj: Float32Array | number[], time: number, profiler?: TimestampProfiler): void {
    this.resize(width, height);
    this.frame = [0, 0, 0];
    this.prepareDraw(viewProj, time);
    let pass = encoder.beginRenderPass({
      colorAttachments: [{ view: this.colorView, loadOp: "clear", storeOp: "store", clearValue: [0, 0, 0, 0] }],
      depthStencilAttachment: { view: this.depthView, depthLoadOp: "clear", depthStoreOp: "store", depthClearValue: 1 },
      timestampWrites: profiler?.timestampWrites("r:grass"),
    });
    pass.setPipeline(this.grass);
    pass.setBindGroup(0, this.groups!.grass);
    pass.draw(6 * 4, this.grassCount);
    if (profiler) {
      // (profiling: the rest of the geometry in its own timed pass)
      pass.end();
      pass = encoder.beginRenderPass({
        colorAttachments: [{ view: this.colorView, loadOp: "load", storeOp: "store" }],
        depthStencilAttachment: { view: this.depthView, depthLoadOp: "load", depthStoreOp: "store" },
        timestampWrites: profiler.timestampWrites("r:wood+leaves+objects"),
      });
    }
    this.drawWood(pass, { logs: this.logs, objects: this.objPipe, leaves: this.leafPipe });
    pass.end();
  }

  /** Draws the fuel into a host's frame (host.ts), tested against and writing its depth: wood,
   * objects and leaves, and the fuel's own grass blades if `grass`. `viewProj` maps the render
   * frame (world - `frame`) to clip. */
  encodeInto(encoder: GPUCommandEncoder, host: HostFrame, viewProj: Float32Array, frame: readonly number[], time: number, grass = false): void {
    if (!host.depthFormat) throw new Error("FuelRenderer.encodeInto: the host frame needs its depthFormat");
    this.frame = frame;
    this.prepareDraw(viewProj, time);
    const p = this.pipelinesFor({ color: host.colorFormat, depth: host.depthFormat, samples: host.sampleCount, reversedZ: host.reversedZ });
    const stencil = host.depthFormat.includes("stencil") ? { stencilLoadOp: "load" as const, stencilStoreOp: "store" as const } : {};
    const pass = encoder.beginRenderPass({
      label: "fuel (host)",
      colorAttachments: [{ view: host.color, ...(host.colorResolve ? { resolveTarget: host.colorResolve } : {}), loadOp: "load", storeOp: "store" }],
      depthStencilAttachment: { view: host.depthAttachment ?? host.depth, depthLoadOp: "load", depthStoreOp: "store", ...stencil },
    });
    if (grass) {
      pass.setPipeline(p.grass);
      pass.setBindGroup(0, this.groups!.grass);
      pass.draw(6 * 4, this.grassCount);
    }
    this.drawWood(pass, p);
    pass.end();
  }

  private prepareDraw(viewProj: Float32Array | number[], time: number): void {
    this.uploadPieces();
    this.uploadLeaves();
    const w = this.solver.params.wind;
    this.device.queue.writeBuffer(this.drawUniform, 0, new Float32Array([...viewProj, this.grassCount, w[0], w[2], time]));
    if (!this.groups) {
      const s = this.shared;
      const b = this.solver.buffers;
      const base = [{ buffer: s.view }, { buffer: s.lutInfo }, { buffer: s.lut }, s.bed, s.core, s.fluence, s.light, s.sampler, this.nearest, { buffer: this.drawUniform }, { buffer: b.fuel }, { buffer: b.fuelX }];
      const group = (extra: GPUBuffer) =>
        this.device.createBindGroup({ layout: this.layout, entries: [...base, { buffer: extra }, { buffer: s.beds }, { buffer: this.sim.surface.buffer }].map((resource, binding) => ({ binding, resource })) });
      this.groups = {
        grass: group(this.pieceBuffer),
        logs: group(this.pieceBuffer),
        leaves: this.leafBuffer ? group(this.leafBuffer) : null,
      };
    }
  }

  private drawWood(pass: GPURenderPassEncoder, p: { logs: GPURenderPipeline; objects: GPURenderPipeline; leaves: GPURenderPipeline }): void {
    const groups = this.groups!;
    if (this.pieceCount > 0) {
      pass.setPipeline(p.logs);
      pass.setBindGroup(0, groups.logs);
      pass.draw(12 * 10, this.pieceCount);
    }
    if (this.solver.objects.length) {
      pass.setPipeline(p.objects);
      pass.setBindGroup(0, groups.logs);
      for (const o of this.solver.objects) {
        const mb = this.meshBuffer(o.mesh);
        let d = this.objDraws.get(o);
        if (!d) {
          const ub = this.device.createBuffer({ size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: "object draw" });
          d = { ub, group: this.device.createBindGroup({ layout: this.objLayout, entries: [{ binding: 0, resource: { buffer: ub } }] }) };
          this.objDraws.set(o, d);
        }
        const info = new Float32Array(20);
        const m = this.solver.objectMatrix(o);
        m[12]! -= this.frame[0]!; m[13]! -= this.frame[1]!; m[14]! -= this.frame[2]!;
        info.set(m, 0);
        info.set([o.mode === "solid" ? 0 : o.mode === "burning" ? 1 : 2, o.size, o.burn?.temperature ?? 1300, 0], 16);
        this.device.queue.writeBuffer(d.ub, 0, info);
        pass.setBindGroup(1, d.group);
        pass.setVertexBuffer(0, mb.vb);
        pass.setIndexBuffer(mb.ib, "uint32");
        pass.drawIndexed(mb.count);
      }
    }
    if (groups.leaves && this.leafCount > 0) {
      pass.setPipeline(p.leaves);
      pass.setBindGroup(0, groups.leaves);
      pass.draw(6, this.leafCount);
    }
  }

  destroy(): void {
    this.color?.destroy();
    this.depth?.destroy();
    this.drawUniform.destroy();
    this.pieceBuffer.destroy();
    this.leafBuffer?.destroy();
    for (const m of this.meshBuffers.values()) { m.vb.destroy(); m.ib.destroy(); }
    for (const d of this.objDraws.values()) d.ub.destroy();
  }
}
