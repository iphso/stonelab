// The fire's side of the world's surface (stack/surface.ts): what the scene's fuel beds are,
// for ground beyond the window, and the kernel that writes a window's ground into the map.
//
// The far-grass pass and the ground shading read the map beyond the window, with the scene's
// beds (BedList) saying where fuel is at all. Ground the fire has never reached reads as laid.
import type { FuelBed } from "./solver.js";
import { FUEL_KINDS } from "./fuel.js";
import { SURFACE_CELL, SURFACE_TEXELS, SURFACE_WGSL } from "../stack/surface.js";

export const MAX_BEDS = 8;

/** WGSL: lookups (needs `world: array<vec4f>` = SurfaceMap.buffer and `beds: Beds` bound by the caller).
 *   worldAt(xz) -> vec4f   the surface map there (bilinear)
 *   worldBed(xz) -> vec4f  the scene's bed there: (kind index, height m, load kg/m^2, 1) or 0s */
export const WORLD_WGSL = /* wgsl */ `${SURFACE_WGSL}
fn worldAt(xz: vec2f) -> vec4f { return surfaceAt(xz); }
struct Beds { count: vec4f, list: array<vec4f, ${MAX_BEDS * 2}> } // (cx, cz, hx|r, hz) (shape 0 box 1 disc, kind, height, load)
fn worldBed(xz: vec2f) -> vec4f {
  for (var i = 0u; i < u32(beds.count.x); i = i + 1u) {
    let a = beds.list[2u * i];
    let b = beds.list[2u * i + 1u];
    let d = xz - a.xy;
    let inside = select(all(abs(d) <= a.zw), length(d) <= a.z, b.x > 0.5);
    if (inside) { return vec4f(b.y, b.z, b.w, 1.0); }
  }
  return vec4f(0.0);
}
`;

/** Packs the scene's beds (and painted grass, deposits of box/disc shape) for the GPU. */
export function packBeds(beds: FuelBed[], extra: { kind: keyof typeof FUEL_KINDS; shape: string; center: [number, number, number]; radius?: number; halfExtents?: [number, number]; height?: number; load?: number }[] = []): Float32Array<ArrayBuffer> {
  const d = new Float32Array(4 + MAX_BEDS * 8);
  const all = [
    ...beds.map((b) => ({ kind: b.kind, disc: !b.halfExtents, cx: b.center[0], cz: b.center[1], hx: b.halfExtents?.[0] ?? b.radius ?? 0, hz: b.halfExtents?.[1] ?? 0, height: b.height, load: b.load })),
    ...extra.filter((e) => e.shape !== "stick" && e.shape !== "map").map((e) => ({ kind: e.kind, disc: e.shape === "disc", cx: e.center[0], cz: e.center[2], hx: e.halfExtents?.[0] ?? e.radius ?? 0, hz: e.halfExtents?.[1] ?? 0, height: e.height, load: e.load })),
  ].slice(0, MAX_BEDS);
  d[0] = all.length;
  all.forEach((b, i) => {
    const k = FUEL_KINDS[b.kind];
    d.set([b.cx, b.cz, b.hx, b.hz, b.disc ? 1 : 0, k.index, b.height ?? k.height, b.load ?? k.load], 4 + i * 8);
  });
  return d;
}

/** Per window column: writes the window's ground into the surface map. `ground` = (water kg/m^2,
 * T max, load, load laid) per column; `O.origin` the window's corner (m), `O.size` its columns (x, z) and
 * cell (m) -- uniforms, so one compile serves every window. */
export function worldUpdateSource(): string {
  return `struct Window { origin: vec4f, size: vec4f }
@group(0) @binding(0) var<uniform> O: Window;
@group(0) @binding(1) var<storage, read> ground: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> world: array<vec4f>;
${SURFACE_WGSL}
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let nx = u32(O.size.x);
  if (gid.x >= nx || gid.y >= u32(O.size.y)) { return; }
  // (one texel per column is enough: texels are bigger than cells, the last write wins)
  let g = ground[gid.x + nx * gid.y];
  let xz = O.origin.xz + (vec2f(gid.xy) + 0.5) * O.size.z;
  let i = surfaceIndex(xz);
  let m = world[i];
  let burnt = select(0.0, clamp(1.0 - g.z / g.w, 0.0, 1.0), g.w > 0.0);
  let charred = max(m.y * m.w, smoothstep(600.0, 800.0, g.y));
  world[i] = vec4f(burnt, charred, clamp(g.x / 0.3, 0.0, 1.0), 1.0);
}`;
}

/** Per surface texel under a window (centre inside it): marks the front (SurfaceMap.front) from the
 * window's ground -- burning where its bed is hot and has fuel left, burnt out where it burnt or went
 * cold after burning, and the fuel load laid. Beyond the windows the front spreads from these (front.ts).
 * One invocation per texel, over the columns whose centres are in it (a texel holds several).
 * T.t0: the window's corner texel (mod the map), T.frac: the corner's offset into it (m), T.size: the
 * window's columns (x, z) and cell (m). */
export function frontUpdateSource(): string {
  return `struct Texels { t0: vec4i, frac: vec4f, size: vec4f }
@group(0) @binding(0) var<uniform> T: Texels;
@group(0) @binding(1) var<storage, read> ground: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> front: array<vec4f>;
const N = ${SURFACE_TEXELS};
const CELL = ${SURFACE_CELL};
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let DX = T.size.z;
  let nx = i32(T.size.x);
  let nz = i32(T.size.y);
  let lo = vec2f(gid.xy) * CELL - T.frac.xy;
  let mid = lo + 0.5 * CELL;
  if (any(mid < vec2f(0.0)) || mid.x >= f32(nx) * DX || mid.y >= f32(nz) * DX) { return; }
  let c0 = max(vec2i(ceil(lo / DX - 0.5)), vec2i(0));
  let c1 = min(vec2i(floor((lo + CELL) / DX - 0.5)), vec2i(nx - 1, nz - 1));
  var hot = 0.0;
  var load = 0.0;
  var laid = 0.0;
  var n = 0;
  for (var k = c0.y; k <= c1.y; k++) {
    for (var i = c0.x; i <= c1.x; i++) {
      let g = ground[u32(i + nx * k)];
      hot = max(hot, g.y);
      load += g.z;
      laid += g.w;
      n++;
    }
  }
  if (n == 0 || laid <= 0.0) { return; }
  let t = (T.t0.xy + vec2i(gid.xy)) % N;
  let idx = u32(t.x + N * t.y);
  var f = front[idx];
  f.x = max(f.x, laid / f32(n));
  let left = load / laid;
  if (f.w >= 0.0 && hot > 650.0 && left > 0.05) { f.w = max(f.w, 1e-3); }
  else if (f.w > 0.0 || left <= 0.05) { f.w = -1.0; }
  front[idx] = f;
}`;
}
