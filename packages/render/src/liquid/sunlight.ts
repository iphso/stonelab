import { createStorageBuffer, createUniformBuffer, uniformStruct, type BoundKernel, type PassSequence, type PipelineCache } from "webgpu-compute-kit";
import { FIELD_WGSL, OPTICS_WGSL, SEA_JOIN, seaFieldWgsl, seaSeam, seamInwardWgsl, solidTraceWgsl } from "./render-shaders.js";
import type { SolidField } from "@stonelab/physics/liquid/solids";
import { oceanDetailWgsl, swellMapWgsl, swellWgsl, type Ocean, type SwellMapRect } from "@stonelab/physics/liquid/ocean";
import { seaInwardWgsl } from "@stonelab/physics/liquid/sea";

/**
 * Sunlight on the floor: caustics and shadows, from light traced the way it actually travels,
 * from the sun through the liquid to the floor.
 *
 * A grid of parallel rays leaves the sun and crosses the same density field the camera
 * raymarches. At each liquid/air interface a ray keeps its Fresnel-transmitted share and
 * refracts (or, on total internal reflection, reflects). Inside the liquid it loses light to
 * Beer-Lambert absorption. Then it lands on the floor (y = 0, inside the tank and out).
 *
 * The rays are not splatted as points, which takes many rays per texel to stop being noise.
 * Instead, neighbouring rays are a mesh: each grid triangle carries its share of the sun's
 * power to the triangle its three corners land on, so the floor's irradiance is that power
 * over the landed area. Where the surface focuses light the triangles shrink and the floor
 * brightens -- caustics, sharp at about one ray per texel (beam tracing, Watt 1990, "Light-
 * water interaction using backward beam tracing"; also Evan Wallace's WebGL Water). A triangle
 * whose corners took different paths (one through the water, one past it, say) spans a
 * discontinuity rather than a smooth patch of surface: its corners' light lands as points. Power is added in
 * fixed point with integer atomics, so every frame's floor is exact and order-independent.
 *
 * The result is the floor's irradiance relative to sunlight at normal incidence (open floor:
 * the cosine of the sun's elevation), in a 2D texture over the floor the tank can shade.
 */

/** Floor texel size in render voxels: finer than the surface grid, since focused light is
 * sharper than the surface that focuses it. */
const TEXEL_PER_VOXEL = 0.5;
/** Ray spacing in floor texels: one ray per render voxel. The surface has no finer detail to
 * focus light with, and focused light still comes out finer than the rays (the triangles
 * shrink); denser rays mostly make sub-texel triangles that cost 4 texels each. */
const RAY_SPACING = 2;
/** Caps on the floor texture and the ray grid (one 32-byte landing per ray). Past them the
 * texels or the ray spacing grow. */
const MAX_TEXELS = 4 << 20;
const MAX_TEXTURE_SIDE = 4096;
const MAX_RAYS = 2 << 20;
/** Fixed-point scale of the irradiance accumulator: units of sunlight per texel. */
const SCALE = 1024;
/** Most texels one ray triangle may cover. Bigger ones are stretched across a silhouette
 * (or grazing): their corners' light lands as points rather than smeared over the floor. */
const MAX_COVER = 64;
const WG = 64;
/** Half-width of sunNormal's central differences, in render voxels (surfaceNormal: 3). */
const SUN_NORMAL_STENCIL = 4;

export const SUN = uniformStruct([
  ["toSun", "vec3f"],
  ["iso", "f32"],
  ["domain", "vec3f"],
  ["voxel", "f32"],
  // The ray grid: rays start on the plane through toSun * far spanned by axisU/axisV, at
  // rectMin + (i, j) * raySpacing in those axes.
  ["axisU", "vec3f"],
  ["far", "f32"],
  ["axisV", "vec3f"],
  ["raySpacing", "f32"],
  ["rectMin", "vec2f"],
  ["rays", "vec2u"],
  // The floor texture: texel (0, 0) starts at floorMin (world x, z); texels are floorTexel
  // square.
  ["floorMin", "vec2f"],
  ["floorDims", "vec2u"],
  ["floorTexel", "f32"],
  // One ray-grid cell's cross-section, in floor texels squared.
  ["cellArea", "f32"],
  // The liquid's Beer-Lambert absorption per meter (the look's, looks.ts).
  ["absorption", "vec3f"],
] as const);

/** The open sea now, for the sun trace (the sea's surface is render-shaders.ts seaHeight):
 * on (0: no sea), still level, how far the swell has grown in (0 to 1), simulated time, and
 * the tank's place in the sea (wrapped, ocean.ts wrapOrigin). */
export const SEA_NOW = uniformStruct([
  ["on", "f32"],
  ["level", "f32"],
  ["ramp", "f32"],
  ["time", "f32"],
  ["origin", "vec2f"],
] as const);

type Vec3 = [number, number, number];

/** Where the floor texture and the ray grid sit for a sun direction over a tank. */
export interface SunLayout {
  toSun: Vec3;
  axisU: Vec3;
  axisV: Vec3;
  far: number;
  rectMin: [number, number];
  raySpacing: number;
  rays: [number, number];
  floorMin: [number, number];
  floorTexel: number;
  floorDims: [number, number];
}

const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const normalize = (a: Vec3): Vec3 => {
  const l = Math.hypot(...a);
  return [a[0] / l, a[1] / l, a[2] / l];
};
const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

/** The floor region the tank's light can reach or shadow (the tank's footprint and its shadow
 * cast along the sun), and a ray grid covering it from the sun. `sea`: how far (m) beyond each
 * side (x0, x1, z0, z1) the open sea's floor is traced too -- there the traced light, through
 * the open sea's own surface, carries on from the tank's, and fades into the analytic estimate
 * (render-shaders.ts sunAt) well clear of the tank. */
export function sunLayout(domain: Vec3, voxel: number, sunDirection: Vec3, sea: [number, number, number, number] = [0, 0, 0, 0]): SunLayout {
  const toSun = normalize(sunDirection);
  if (toSun[1] < 0.05) throw new Error("the sun must be above the horizon");
  const axisU = normalize(Math.abs(toSun[1]) > 0.999 ? cross(toSun, [1, 0, 0]) : cross(toSun, [0, 1, 0]));
  const axisV = cross(axisU, toSun);
  const corners: Vec3[] = [];
  for (let n = 0; n < 8; n++) corners.push([n & 1 ? domain[0] : 0, n & 2 ? domain[1] : 0, n & 4 ? domain[2] : 0]);

  // Every box corner's shadow on the floor bounds the region.
  let texel = voxel * TEXEL_PER_VOXEL;
  const lo = [Infinity, Infinity];
  const hi = [-Infinity, -Infinity];
  for (const c of corners) {
    const s = c[1] / toSun[1];
    const q = [c[0] - toSun[0] * s, c[2] - toSun[2] * s];
    for (let a = 0; a < 2; a++) {
      lo[a] = Math.min(lo[a]!, q[a]!);
      hi[a] = Math.max(hi[a]!, q[a]!);
    }
  }
  lo[0] = Math.min(lo[0]!, -sea[0]);
  hi[0] = Math.max(hi[0]!, domain[0] + sea[1]);
  lo[1] = Math.min(lo[1]!, -sea[2]);
  hi[1] = Math.max(hi[1]!, domain[2] + sea[3]);
  const dimsAt = (t: number): [number, number] => [0, 1].map((a) => Math.ceil((hi[a]! - lo[a]!) / t) + 4) as [number, number];
  let floorDims = dimsAt(texel);
  while (floorDims[0] * floorDims[1] > MAX_TEXELS || Math.max(...floorDims) > MAX_TEXTURE_SIDE) {
    texel *= 1.25;
    floorDims = dimsAt(texel);
  }
  // Two texels of margin all round.
  const floorMin: [number, number] = [lo[0]! - 2 * texel, lo[1]! - 2 * texel];

  // The ray grid: light-space bounds of the floor region and the box.
  const region: Vec3[] = [...corners];
  for (const [x, z] of [
    [0, 0],
    [1, 0],
    [0, 1],
    [1, 1],
  ] as const) {
    region.push([floorMin[0] + x * floorDims[0] * texel, 0, floorMin[1] + z * floorDims[1] * texel]);
  }
  const u = region.map((p) => dot(p, axisU));
  const v = region.map((p) => dot(p, axisV));
  const rectMin: [number, number] = [Math.min(...u), Math.min(...v)];
  const extent = [Math.max(...u) - rectMin[0], Math.max(...v) - rectMin[1]];
  let raySpacing = texel * RAY_SPACING;
  const raysAt = (s: number): [number, number] => extent.map((e) => Math.ceil(e / s) + 1) as [number, number];
  let rays = raysAt(raySpacing);
  while (rays[0] * rays[1] > MAX_RAYS) {
    raySpacing *= 1.25;
    rays = raysAt(raySpacing);
  }
  const far = Math.max(...region.map((p) => dot(p, toSun))) + 1;
  return { toSun, axisU, axisV, far, rectMin, raySpacing, rays, floorMin, floorTexel: texel, floorDims };
}

const SUN_BINDING = `${SUN.wgsl("Sun")}
@group(0) @binding(0) var<uniform> view: Sun;`;

/** One thread per ray: where it lands on the floor (in floor texels), the path it took, and
 * how much of each colour arrives. */
export function sunTraceSource(solids: SolidField | null = null, ocean: Ocean | null = null, swellMap: SwellMapRect | null = null, seaSides = 0): string {
  return /* wgsl */ `
${SUN_BINDING}
@group(0) @binding(1) var field: texture_3d<f32>;
@group(0) @binding(2) var fieldSampler: sampler;
// Per ray, two vec4s: (texel x, texel y, path signature, 1 if it landed), (rgb arriving, 0).
@group(0) @binding(3) var<storage, read_write> landings: array<vec4f>;
@group(0) @binding(4) var<storage, read> occupancy: array<u32>;
@group(0) @binding(5) var<uniform> sea: SeaNow;
@group(0) @binding(6) var<storage, read> seaEdge: array<f32>;
${ocean ? `@group(0) @binding(7) var swellMap: texture_2d<f32>;
@group(0) @binding(8) var oceanDetail: texture_2d_array<f32>;
@group(0) @binding(9) var oceanSampler: sampler;` : ""}
${oceanDetailWgsl(ocean, "sea.origin")}
${FIELD_WGSL}
${OPTICS_WGSL}
${solidTraceWgsl(solids)}

// The liquid's normal for refraction: like surfaceNormal, from a wider stencil.
// Caustics magnify normal noise -- over half a meter of water, a degree moves light a few
// millimetres -- and at surfaceNormal's scale the particles' bumps turn a calm surface into
// a crazed web of caustics.
fn sunNormal(p: vec3f) -> vec3f {
  let e = view.voxel * ${SUN_NORMAL_STENCIL};
  let g = -vec3f(
    densityAt(p + vec3f(e, 0.0, 0.0)) - densityAt(p - vec3f(e, 0.0, 0.0)),
    densityAt(p + vec3f(0.0, e, 0.0)) - densityAt(p - vec3f(0.0, e, 0.0)),
    densityAt(p + vec3f(0.0, 0.0, e)) - densityAt(p - vec3f(0.0, 0.0, e)),
  );
  return select(vec3f(0.0, 1.0, 0.0), normalize(g), dot(g, g) > 1e-12);
}

${SEA_NOW.wgsl("SeaNow")}
${swellWgsl(ocean, "sea.origin")}
${swellMapWgsl(ocean, swellMap, "fieldSampler")}
${seaInwardWgsl(seaSides, "view.domain.xz")}
${seamInwardWgsl(ocean, seaSides, "view.domain.xz")}

// How much of the simulated water's height at the tank's edge the open sea's surface takes
// on at xz (render-shaders.ts seaHeight).
fn seaJoin(xz: vec2f) -> f32 { return exp(min(seaInward(xz), 0.0) / ${SEA_JOIN.toFixed(1)}); }

// The open sea's surface (render-shaders.ts seaHeight, and its gradient): the swell, raised
// or lowered to meet the simulated water at the tank's edge.
fn seaY(xz: vec2f) -> f32 {
  return sea.level + sea.ramp * swellAt(xz, sea.time).x + seaEdge[0] * seaJoin(xz);
}
fn seaHeightNow(p: vec3f) -> f32 { return seaY(p.xz); }
${seaFieldWgsl("sea.on > 0.5", seaSeam(ocean))}
fn seaSlope(xz: vec2f) -> vec2f {
  let e = 1e-3;
  let join = seaEdge[0] * vec2f(seaJoin(xz + vec2f(e, 0.0)) - seaJoin(xz - vec2f(e, 0.0)), seaJoin(xz + vec2f(0.0, e)) - seaJoin(xz - vec2f(0.0, e))) / (2.0 * e);
  // With the detail, filtered to the rays' spacing (finer, it would only scatter them).
  let spacing = view.raySpacing;
  let detail = oceanDetailAt(xz, vec2f(spacing, 0.0), vec2f(0.0, spacing)).yz;
  return sea.ramp * (swellAt(xz, sea.time).yz + detail) + join;
}

// The simulated water's normal near the seam, with the open sea's detail on it, fading out
// inwards -- as the camera sees it (render-shaders.ts fragmentMain). Without it the seam's
// blend into the swell (seaField), smooth at the rays' scale, lit the bed under it evenly:
// a plain band between the open sea's caustics and the simulated water's.
fn seamNormal(p: vec3f, n: vec3f) -> vec3f {
  if (sea.on < 0.5 || seamInward(p.xz) >= 2.0 * ${seaSeam(ocean).toFixed(2)}) { return n; }
  let w = 1.0 - smoothstep(0.0, 2.0 * ${seaSeam(ocean).toFixed(2)}, seamInward(p.xz));
  let spacing = view.raySpacing;
  let detail = oceanDetailAt(p.xz, vec2f(spacing, 0.0), vec2f(0.0, spacing)).yz;
  return normalize(n - vec3f(detail.x, 0.0, detail.y) * (w * sea.ramp));
}

// Down through the open sea's surface at xz: the refracted direction, and the share of the
// light let through (w).
fn intoSea(d: vec3f, xz: vec2f) -> vec4f {
  let g = seaSlope(xz);
  let n = normalize(vec3f(-g.x, 1.0, -g.y));
  let F = fresnel(clamp(-dot(d, n), 0.0, 1.0), 1.0 / WATER_IOR);
  return vec4f(refract(d, n, 1.0 / WATER_IOR), 1.0 - F);
}

// Where a ray down from the sun meets the open sea outside the tank's footprint, or -1.
fn seaHit(ro: vec3f, d: vec3f) -> f32 {
  if (sea.on < 0.5 || d.y > -1e-5) { return -1.0; }
  var t = (sea.level - ro.y) / d.y;
  for (var i = 0; i < 4; i = i + 1) { t = (seaY(ro.xz + d.xz * max(t, 0.0)) - ro.y) / d.y; }
  let p = ro + d * t;
  if (t <= 0.0 || (all(p.xz >= vec2f(0.0)) && all(p.xz <= view.domain.xz))) { return -1.0; }
  return t;
}

// Interfaces a ray may cross, and the density samples it may spend crossing the tank.
const MAX_EVENTS = 6;
const BUDGET = 512;

@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let id = gid.x + gid.y * nwg.x * ${WG}u;
  if (id >= view.rays.x * view.rays.y) { return; }
  let uv = view.rectMin + vec2f(f32(id % view.rays.x), f32(id / view.rays.x)) * view.raySpacing;
  let ro = view.axisU * uv.x + view.axisV * uv.y + view.toSun * view.far;
  var d = -view.toSun;
  var p = ro;
  var arriving = vec3f(1.0);
  var refractions = 0u;
  var reflections = 0u;
  var landed = true;
  var budget = BUDGET;
  // Set when the ray stops on a solid: it lands there, not on the floor.
  var onSolid = false;
  var inLiquid = false;

  var box = boxHit(ro, d, vec3f(0.0), view.domain);
  let boxIn = select(1e30, box.x, box.x < box.y);
  // The open sea outside the tank, if the ray meets it first: it refracts there and goes on
  // under water -- into the tank through its side (the sea continuing as the simulated
  // water), or to the sea bed. (Without it, light reached the sea bed round the tank
  // unattenuated, and entered the tank's seaward side as if through glass: a bright bed
  // outside, a dark strip just inside.)
  var seaT = seaHit(ro, d);
  if (seaT > boxIn) { seaT = -1.0; }
  // A solid above the tank (or the sea) takes the light first.
  let before = traceSolid(ro, d, select(boxIn, seaT, seaT >= 0.0));
  var entering = box.x < box.y;
  var origin = ro;
  if (before >= 0.0) {
    p = ro + d * before;
    onSolid = true;
    entering = false;
  } else if (seaT >= 0.0) {
    p = ro + d * seaT;
    let bent = intoSea(d, p.xz);
    d = bent.xyz;
    arriving = arriving * bent.w;
    refractions = 1u;
    inLiquid = true;
    origin = p;
    box = boxHit(p, d, vec3f(0.0), view.domain);
    entering = box.x < box.y;
    let under = traceSolid(p, d, select(1e30, box.x, entering));
    if (under >= 0.0) {
      arriving = arriving * exp(-under * view.absorption);
      p = p + d * under;
      onSolid = true;
      entering = false;
    } else if (entering) {
      arriving = arriving * exp(-max(box.x, 0.0) * view.absorption);
    }
  }
  if (entering) {
    p = origin + d * max(box.x, 0.0);
    // Liquid against the glass where the ray comes in: the wall is the interface.
    var atInterface = densityAt(p) >= view.iso;
    var n = boxEntryNormal(origin, d);
    // In through a side from the open sea, the two waters meet there: no interface, just
    // whichever medium the tank has at that point. (From above the sea into water in the
    // tank, the sea's surface is crossed on the way: it bends the light, as it would have a
    // little further out.)
    if (sea.on > 0.5 && n.y == 0.0) {
      if (atInterface && !inLiquid) {
        let bent = intoSea(d, p.xz);
        d = bent.xyz;
        arriving = arriving * bent.w;
        refractions = refractions + 1u;
      }
      inLiquid = atInterface;
      atInterface = false;
    }
    var event = 0;
    loop {
      if (atInterface) {
        if (event >= MAX_EVENTS) { landed = false; break; }
        event = event + 1;
        let facing = select(n, -n, inLiquid);
        let eta = select(1.0 / WATER_IOR, WATER_IOR, inLiquid);
        let cosI = clamp(-dot(d, facing), 0.0, 1.0);
        let F = fresnel(cosI, eta);
        if (F >= 1.0) {
          d = reflect(d, facing);
          reflections = reflections + 1u;
        } else {
          arriving = arriving * (1.0 - F);
          d = refract(d, facing, eta);
          inLiquid = !inLiquid;
          refractions = refractions + 1u;
        }
      }

      // Travel through the medium to the next interface, out of the tank, or to a solid.
      let tankT = boxHit(p, d, vec3f(0.0), view.domain).y;
      let solidT = traceSolid(p, d, tankT);
      let exitT = select(tankT, solidT, solidT >= 0.0);
      let stepLen = view.voxel * select(0.8, 1.25, inLiquid);
      var t = select(0.0, view.voxel * 0.75, atInterface);
      var prevT = 0.0;
      var crossed = false;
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
        let density = densityAt(p + d * t);
        empty = density == 0.0;
        if ((density >= view.iso) != inLiquid) { crossed = true; break; }
        prevT = t;
        t = t + stepLen;
      }
      if (budget <= 0) { landed = false; break; }
      if (crossed) {
        var a = prevT;
        var b = t;
        for (var j = 0; j < 5; j = j + 1) {
          let m = 0.5 * (a + b);
          if ((densityAt(p + d * m) >= view.iso) != inLiquid) { b = m; } else { a = m; }
        }
        t = b;
      } else {
        t = max(exitT, 0.0);
      }
      if (inLiquid) { arriving = arriving * exp(-t * view.absorption); }
      let start = p;
      p = p + d * t;
      if (crossed) {
        n = seamNormal(p, sunNormal(p));
        atInterface = true;
        continue;
      }
      if (solidT >= 0.0) {
        onSolid = true;
        break;
      }
      // Leaving the tank. In air, or down through the floor: on to the landing.
      let out = boxExitNormal(start, d);
      if (out.y < -0.5) { break; }
      // Out through a side into the open sea: water below its surface, air above. The side
      // is no interface: the two waters meet there. Out of air in the tank into water, the
      // sea's surface is crossed on the way and bends the light, as it would have a little
      // further out (left straight, these rays landed out of order among their bent
      // neighbours, a dashed line of scattered light along the side).
      if (sea.on > 0.5 && out.y == 0.0) {
        let under = p.y < seaY(p.xz);
        if (under && !inLiquid) {
          let bent = intoSea(d, p.xz);
          d = bent.xyz;
          arriving = arriving * bent.w;
          refractions = refractions + 1u;
        }
        inLiquid = under;
        break;
      }
      if (!inLiquid) { break; }
      // Out of the liquid through a glass wall: the wall is the interface (the glass itself
      // is taken as thin, so only water to air bends the ray).
      n = out;
      atInterface = true;
    }
  }

  // On to a solid or the floor.
  var land = p;
  if (!onSolid) {
    // Out of the tank in air, over the open sea: into it.
    if (!inLiquid) {
      let down = seaHit(p, d);
      if (down >= 0.0 && traceSolid(p, d, down) < 0.0) {
        p = p + d * down;
        let bent = intoSea(d, p.xz);
        d = bent.xyz;
        arriving = arriving * bent.w;
        refractions = refractions + 1u;
        inLiquid = true;
      }
    }
    if (d.y > -1e-4) { landed = false; }
    let floorT = -p.y / min(d.y, -1e-4);
    let solidT = traceSolid(p, d, floorT);
    let toLand = select(floorT, solidT, solidT >= 0.0);
    land = p + d * toLand;
    // Still under the open sea (the tank's floor or walls are the only other way out in water).
    if (inLiquid) { arriving = arriving * exp(-toLand * view.absorption); }
  }
  // Stored by its line towards the sun: where that line meets the floor (the first surface
  // along each such line is the one the light reaches; render-shaders.ts sunAt).
  let foot = land.xz - view.toSun.xz * (land.y / view.toSun.y);
  let texel = (foot - view.floorMin) / view.floorTexel;
  landings[2u * id] = vec4f(texel, f32(refractions + 16u * reflections), select(0.0, 1.0, landed));
  landings[2u * id + 1u] = vec4f(arriving, 0.0);
}
`;
}

/** One thread per ray-grid cell: its two triangles' power onto the floor texels they land
 * on (see the file comment). */
export function sunSplatSource(): string {
  return /* wgsl */ `
${SUN_BINDING}
@group(0) @binding(1) var<storage, read> landings: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> irradiance: array<atomic<u32>>;

// Per texel, six sums: the smooth light's rgb (layer 0), then the scattered light's (layer 1).
fn deposit(c: vec2i, e: vec3f, layer: u32) {
  if (any(c < vec2i(0)) || any(c >= vec2i(view.floorDims))) { return; }
  let i = 6u * (u32(c.x) + view.floorDims.x * u32(c.y)) + 3u * layer;
  let v = vec3u(e * ${SCALE}.0 + 0.5);
  if (v.x != 0u) { atomicAdd(&irradiance[i], v.x); }
  if (v.y != 0u) { atomicAdd(&irradiance[i + 1u], v.y); }
  if (v.z != 0u) { atomicAdd(&irradiance[i + 2u], v.z); }
}

// Power landing within a texel or so: bilinearly onto the four texels around it.
fn depositPoint(g: vec2f, power: vec3f, layer: u32) {
  // Far off the floor (or NaN): lands nowhere, and must not reach the integer conversion.
  if (!all(abs(g) < vec2f(1e6))) { return; }
  let h = g - vec2f(0.5);
  let c = vec2i(floor(h));
  let f = h - vec2f(c);
  deposit(c, power * (1.0 - f.x) * (1.0 - f.y), layer);
  deposit(c + vec2i(1, 0), power * f.x * (1.0 - f.y), layer);
  deposit(c + vec2i(0, 1), power * (1.0 - f.x) * f.y, layer);
  deposit(c + vec2i(1, 1), power * f.x * f.y, layer);
}

fn edge(a: vec2f, b: vec2f, q: vec2f) -> f32 {
  let ab = b - a;
  let aq = q - a;
  return ab.x * aq.y - ab.y * aq.x;
}

// Whether q is inside the triangle's edge a -> b (s: the triangle's winding). A point exactly
// on an edge belongs to one of the two triangles sharing it (a top-left rule: the shared edge
// runs opposite ways round them), so triangles that tile the floor cover each texel once.
fn inside(a: vec2f, b: vec2f, q: vec2f, s: f32) -> bool {
  let e = s * edge(a, b, q);
  if (e != 0.0) { return e > 0.0; }
  let ab = (b - a) * s;
  return ab.y < 0.0 || (ab.y == 0.0 && ab.x > 0.0);
}

fn covers(a: vec2f, b: vec2f, c: vec2f, q: vec2f, s: f32) -> bool {
  return inside(a, b, q, s) && inside(b, c, q, s) && inside(c, a, q, s);
}

// A triangle whose corners took different paths: no smooth patch of light, so each corner
// that landed brings its third of the power to where it landed (scattered light, as a splash
// scatters it, rather than none).
fn scattered(a: vec4f, b: vec4f, c: vec4f, ta: vec3f, tb: vec3f, tc: vec3f) {
  let third = view.cellArea * 0.5 / 3.0;
  if (a.w != 0.0) { depositPoint(a.xy, ta * third, 1u); }
  if (b.w != 0.0) { depositPoint(b.xy, tb * third, 1u); }
  if (c.w != 0.0) { depositPoint(c.xy, tc * third, 1u); }
}

// A triangle of rays i, j, k: its irradiance (power over its area) at each texel centre it
// covers. Triangles tile the floor, so that is the irradiance sampled at every texel, smooth
// where the light is. (Sharing the power equally among the covered texels instead is exact
// per triangle but not smooth: a triangle of 2.3 texels covers 2 or 3 centres depending on
// where it lies, and the regular grid of undisturbed light came out as a moire hatch, which
// set the floor the sun pass covers apart from the plain sunlight round it.) A triangle
// smaller than a texel -- light focused into a caustic -- or a sliver that covers no centre
// lands at its centroid with its whole power instead.
fn triangle(i: u32, j: u32, k: u32) {
  let a = landings[2u * i];
  let b = landings[2u * j];
  let c = landings[2u * k];
  let ta = landings[2u * i + 1u].rgb;
  let tb = landings[2u * j + 1u].rgb;
  let tc = landings[2u * k + 1u].rgb;
  if (a.w * b.w * c.w == 0.0 || a.z != b.z || a.z != c.z) {
    scattered(a, b, c, ta, tb, tc);
    return;
  }
  let power = view.cellArea * 0.5 * (ta + tb + tc) / 3.0;
  // Checked in floats, before any conversion to integers: a ray grazing out of a splash
  // lands kilometres away (or at NaN), and its texel bounds would overflow i32 -- a span
  // product that wraps small, or a loop bound at i32 max that never ends, hangs the GPU.
  let fmin = min(a.xy, min(b.xy, c.xy));
  let fmax = max(a.xy, max(b.xy, c.xy));
  let reach = vec2f(view.floorDims) + vec2f(${MAX_COVER}.0);
  if (!(all(fmax - fmin <= vec2f(${MAX_COVER}.0)) && all(fmin >= vec2f(-${MAX_COVER}.0)) && all(fmax <= reach))) {
    scattered(a, b, c, ta, tb, tc);
    return;
  }
  let lo = vec2i(ceil(min(a.xy, min(b.xy, c.xy)) - vec2f(0.5)));
  let hi = vec2i(floor(max(a.xy, max(b.xy, c.xy)) - vec2f(0.5)));
  let span = hi - lo + vec2i(1);
  let centroid = (a.xy + b.xy + c.xy) / 3.0;
  if (span.x <= 0 || span.y <= 0) {
    depositPoint(centroid, power, 0u);
    return;
  }
  if (span.x * span.y > ${MAX_COVER}) {
    scattered(a, b, c, ta, tb, tc);
    return;
  }
  let doubled = edge(a.xy, b.xy, c.xy);
  let area = 0.5 * abs(doubled);
  let s = sign(doubled);
  var covered = 0u;
  for (var y = lo.y; y <= hi.y; y = y + 1) {
    for (var x = lo.x; x <= hi.x; x = x + 1) {
      if (covers(a.xy, b.xy, c.xy, vec2f(f32(x), f32(y)) + vec2f(0.5), s)) { covered = covered + 1u; }
    }
  }
  if (covered == 0u || area < 1.0) {
    depositPoint(centroid, power, 0u);
    return;
  }
  let share = power / area;
  for (var y = lo.y; y <= hi.y; y = y + 1) {
    for (var x = lo.x; x <= hi.x; x = x + 1) {
      if (covers(a.xy, b.xy, c.xy, vec2f(f32(x), f32(y)) + vec2f(0.5), s)) { deposit(vec2i(x, y), share, 0u); }
    }
  }
}

@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let id = gid.x + gid.y * nwg.x * ${WG}u;
  let cells = view.rays - vec2u(1u);
  if (id >= cells.x * cells.y) { return; }
  let i = id % cells.x;
  let j = id / cells.x;
  let r00 = i + view.rays.x * j;
  let r10 = r00 + 1u;
  let r01 = r00 + view.rays.x;
  let r11 = r01 + 1u;
  triangle(r00, r10, r11);
  triangle(r00, r11, r01);
}
`;
}

/** Radius, in floor texels, of the scattered light's blur (a tent, done separably). */
const SCATTER_RADIUS = 16;

const SUMS_WGSL = /* wgsl */ `
fn sums(c: vec2i, layer: u32) -> vec3f {
  let q = clamp(c, vec2i(0), vec2i(view.floorDims) - vec2i(1));
  let i = 6u * (u32(q.x) + view.floorDims.x * u32(q.y)) + 3u * layer;
  return vec3f(f32(irradiance[i]), f32(irradiance[i + 1u]), f32(irradiance[i + 2u]));
}`;

/** The scattered light's blur along x, into \`blurred\` (rgb + pad per texel). */
export function sunScatterSource(): string {
  return /* wgsl */ `
${SUN_BINDING}
@group(0) @binding(1) var<storage, read> irradiance: array<u32>;
@group(0) @binding(2) var<storage, read_write> blurred: array<vec4f>;
${SUMS_WGSL}
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (any(gid.xy >= view.floorDims)) { return; }
  let c = vec2i(gid.xy);
  var sum = vec3f(0.0);
  for (var x = -${SCATTER_RADIUS}; x <= ${SCATTER_RADIUS}; x = x + 1) {
    sum = sum + sums(c + vec2i(x, 0), 1u) * f32(${SCATTER_RADIUS + 1} - abs(x));
  }
  blurred[gid.x + view.floorDims.x * gid.y] = vec4f(sum / ${(SCATTER_RADIUS + 1) ** 2}.0, 0.0);
}
`;
}

/** The floor texture: the smooth light through a 3x3 tent (it softens the pixel-scale
 * stair-steps of rasterized triangles, not the caustics), plus the scattered light's blur
 * along y -- what comes through foam, bubbles and splashes arrives diffuse, not as the specks
 * of the few rays that sample it. */
export function sunResolveSource(): string {
  return /* wgsl */ `
${SUN_BINDING}
@group(0) @binding(1) var<storage, read> irradiance: array<u32>;
@group(0) @binding(2) var<storage, read> blurred: array<vec4f>;
@group(0) @binding(3) var floorLight: texture_storage_2d<rgba16float, write>;
${SUMS_WGSL}
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (any(gid.xy >= view.floorDims)) { return; }
  let c = vec2i(gid.xy);
  var sharp = vec3f(0.0);
  for (var y = -1; y <= 1; y = y + 1) {
    for (var x = -1; x <= 1; x = x + 1) {
      sharp = sharp + sums(c + vec2i(x, y), 0u) * f32((2 - abs(x)) * (2 - abs(y)));
    }
  }
  var scattered = vec3f(0.0);
  for (var y = -${SCATTER_RADIUS}; y <= ${SCATTER_RADIUS}; y = y + 1) {
    let q = clamp(c.y + y, 0, i32(view.floorDims.y) - 1);
    scattered = scattered + blurred[u32(c.x) + view.floorDims.x * u32(q)].rgb * f32(${SCATTER_RADIUS + 1} - abs(y));
  }
  textureStore(floorLight, c, vec4f((sharp / 16.0 + scattered / ${(SCATTER_RADIUS + 1) ** 2}.0) / ${SCALE}.0, 1.0));
}
`;
}

/** Profiler labels of SunLight.encode's passes. */
export const SUN_SECTIONS = ["sun trace", "sun splat", "sun resolve"] as const;

/** The sun pass's buffers and kernels (see the file comment); `encode` runs it on the field
 * as last resolved. */
export class SunLight {
  readonly layout: SunLayout;
  /** Floor irradiance, rgb, relative to sunlight at normal incidence. */
  readonly texture: GPUTexture;
  private readonly params: GPUBuffer;
  private readonly sea: GPUBuffer;
  private readonly seaScratch = new ArrayBuffer(SEA_NOW.byteSize);
  private readonly landings: GPUBuffer;
  private readonly irradiance: GPUBuffer;
  private readonly trace: BoundKernel;
  private readonly splat: BoundKernel;
  private readonly scatter: BoundKernel;
  private readonly blurred: GPUBuffer;
  private readonly resolve: BoundKernel;

  constructor(
    device: GPUDevice,
    private readonly pipelines: PipelineCache,
    field: GPUTexture,
    sampler: GPUSampler,
    /** Empty-space blocks (render-shaders.ts occupancySource). */
    occupancy: GPUBuffer,
    /** The open sea's edge offset (render-shaders.ts seaEdgeSource). */
    seaEdge: GPUBuffer,
    options: { domain: Vec3; voxel: number; iso: number; sunDirection: Vec3; absorption: Vec3; solids?: SolidField | null; sea?: [number, number, number, number]; seaSides?: number; ocean?: { ocean: Ocean; swellMap: GPUTexture; rect: SwellMapRect; detail: GPUTexture; sampler: GPUSampler } | null },
  ) {
    const layout = sunLayout(options.domain, options.voxel, options.sunDirection, options.sea);
    this.layout = layout;
    const [fx, fz] = layout.floorDims;
    this.params = createUniformBuffer(
      device,
      SUN.pack({
        toSun: layout.toSun,
        iso: options.iso,
        domain: options.domain,
        voxel: options.voxel,
        axisU: layout.axisU,
        far: layout.far,
        axisV: layout.axisV,
        raySpacing: layout.raySpacing,
        rectMin: layout.rectMin,
        rays: layout.rays,
        floorMin: layout.floorMin,
        floorDims: layout.floorDims,
        floorTexel: layout.floorTexel,
        cellArea: (layout.raySpacing / layout.floorTexel) ** 2,
        absorption: options.absorption,
      }),
      "sun params",
    );
    this.sea = createUniformBuffer(device, this.seaScratch, "sun sea");
    this.landings = createStorageBuffer(device, layout.rays[0] * layout.rays[1] * 32, 0, "sun landings");
    this.irradiance = createStorageBuffer(device, fx * fz * 24, 0, "floor irradiance accumulator");
    this.blurred = createStorageBuffer(device, fx * fz * 16, 0, "scattered floor light, blurred along x");
    this.texture = device.createTexture({
      label: "floor light",
      size: [fx, fz],
      format: "rgba16float",
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
    });
    const pc = pipelines;
    this.trace = pc.bind(pc.getPipeline(`sun trace${options.solids ? " (solids)" : ""}${options.ocean ? " (ocean)" : ""} sides ${options.seaSides ?? 0}`, sunTraceSource(options.solids ?? null, options.ocean?.ocean ?? null, options.ocean?.rect ?? null, options.seaSides ?? 0)), [this.params, field.createView(), sampler, this.landings, occupancy, this.sea, seaEdge, ...(options.ocean ? [options.ocean.swellMap.createView(), options.ocean.detail.createView({ dimension: "2d-array" }), options.ocean.sampler] : [])], "sun trace");
    this.splat = pc.bind(pc.getPipeline("sun splat", sunSplatSource()), [this.params, this.landings, this.irradiance], "sun splat");
    this.scatter = pc.bind(pc.getPipeline("sun scatter", sunScatterSource()), [this.params, this.irradiance, this.blurred], "sun scatter");
    this.resolve = pc.bind(pc.getPipeline("sun resolve", sunResolveSource()), [this.params, this.irradiance, this.blurred, this.texture.createView()], "sun resolve");
  }

  /** Bytes of GPU memory for a layout (the render panel's estimate). */
  static bytes(layout: SunLayout): number {
    const texels = layout.floorDims[0] * layout.floorDims[1];
    return layout.rays[0] * layout.rays[1] * 32 + texels * (24 + 16 + 8);
  }

  /** The open sea as it is this frame (SEA_NOW; on 0 without one), before encode. */
  setSea(queue: GPUQueue, sea: { on: number; level: number; ramp: number; time: number; origin: [number, number] }): void {
    SEA_NOW.packInto(this.seaScratch, sea);
    queue.writeBuffer(this.sea, 0, this.seaScratch);
  }

  /** Before the compute pass: the accumulator starts empty each frame. */
  clear(encoder: GPUCommandEncoder): void {
    encoder.clearBuffer(this.irradiance);
  }

  /** The pass, as SUN_SECTIONS of `seq`. */
  encode(seq: PassSequence): void {
    const { rays, floorDims } = this.layout;
    seq.section("sun trace", (pass) => this.pipelines.runLinear(pass, this.trace, rays[0] * rays[1], WG));
    seq.section("sun splat", (pass) => this.pipelines.runLinear(pass, this.splat, (rays[0] - 1) * (rays[1] - 1), WG));
    seq.section("sun resolve", (pass) => {
      this.pipelines.run(pass, this.scatter, Math.ceil(floorDims[0] / 8), Math.ceil(floorDims[1] / 8));
      this.pipelines.run(pass, this.resolve, Math.ceil(floorDims[0] / 8), Math.ceil(floorDims[1] / 8));
    });
  }

  destroy(): void {
    for (const b of [this.params, this.sea, this.landings, this.irradiance, this.blurred]) b.destroy();
    this.texture.destroy();
  }
}
