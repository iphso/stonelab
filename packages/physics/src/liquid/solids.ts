/**
 * Scene solids as a signed distance field: negative inside a solid, positive outside, zero on
 * its surface. A scene lists solid shapes and holes (holes cut through every shape), and
 * `solidField` turns the list into the same field twice -- in TS (seeding, tests) and as WGSL
 * `fn sceneSdf(p: vec3f) -> f32` (the kernels and the renderer) -- so the two cannot drift.
 *
 * The solver takes from the field (shaders.ts):
 *   - each grid face's aperture, the fraction of it open to liquid, from the field at its four
 *     corners (`fractionInside`, Bridson's "Fluid Simulation for Computer Graphics", 2nd ed.,
 *     after Batty, Bertails & Bridson 2007): the pressure solve weighs each face by it, so a
 *     slope or a cylinder is felt as itself rather than as a staircase of cells;
 *   - solid cells: every corner inside (all six faces closed);
 *   - collisions: a particle that ends a substep inside is pushed back out along the field's
 *     gradient, to just outside the surface.
 */

import { staticBox, staticHeightfield, type StaticField } from "../rigid/world";

type Vec3 = [number, number, number];

/** What a solid looks like (render-shaders.ts solidAlbedo): a pattern in two colours. */
export interface SolidMaterial {
  pattern: "plain" | "concrete" | "facade" | "sand" | "rock" | "meadow";
  /** Main and secondary colour (linear RGB albedo). */
  a: Vec3;
  b: Vec3;
}

export const MATERIALS = {
  concrete: { pattern: "concrete", a: [0.48, 0.47, 0.44], b: [0.36, 0.35, 0.33] },
  asphalt: { pattern: "concrete", a: [0.13, 0.13, 0.14], b: [0.09, 0.09, 0.1] },
  /** Building fronts (walls a, window glass b): storeys of windows over shopfronts. */
  brick: { pattern: "facade", a: [0.4, 0.17, 0.11], b: [0.05, 0.07, 0.09] },
  plaster: { pattern: "facade", a: [0.72, 0.66, 0.55], b: [0.05, 0.07, 0.09] },
  sand: { pattern: "sand", a: [0.6, 0.5, 0.36], b: [0.44, 0.35, 0.24] },
  rock: { pattern: "rock", a: [0.32, 0.3, 0.27], b: [0.18, 0.17, 0.16] },
  glass: { pattern: "plain", a: [0.6, 0.62, 0.62], b: [0.6, 0.62, 0.62] },
  /** Hillsides (at 1:50): rough pasture mottled at several scales, dry patches, dark scrub, rock on the
   * steep ground. */
  grass: { pattern: "meadow", a: [0.16, 0.22, 0.08], b: [0.07, 0.1, 0.045] },
  /** Painted surfaces: a lighthouse, a harbour office. */
  paint: { pattern: "plain", a: [0.78, 0.77, 0.74], b: [0.78, 0.77, 0.74] },
  /** Shipping containers and harbour cranes (plain paint). */
  containerRed: { pattern: "plain", a: [0.42, 0.09, 0.06], b: [0.42, 0.09, 0.06] },
  containerBlue: { pattern: "plain", a: [0.08, 0.16, 0.33], b: [0.08, 0.16, 0.33] },
  containerGreen: { pattern: "plain", a: [0.12, 0.25, 0.16], b: [0.12, 0.25, 0.16] },
  crane: { pattern: "plain", a: [0.6, 0.36, 0.08], b: [0.6, 0.36, 0.08] },
} satisfies Record<string, SolidMaterial>;
export type MaterialKey = keyof typeof MATERIALS;

const PATTERNS = { plain: 0, concrete: 1, facade: 2, sand: 3, rock: 4, meadow: 5 } as const;

/** Ground as a height over x and z (everything below it solid): a profile along x and one
 * along z (each a list of (coordinate, height) points joined by smoothsteps, held level
 * past its ends) added together, plus Gaussian mounds and a gentle ripple of sines. Written
 * out the same in TS and WGSL, so the two agree. */
export interface Terrain {
  alongX: [number, number][];
  alongZ?: [number, number][];
  mounds?: { x: number; z: number; radius: number; height: number }[];
  /** Ridges straight across z: the ground rises by `height` from x0 to x1 and falls back from x1 to x2 (smoothsteps,
   * as the profiles), on top of the rest -- a reef across a bay. */
  ridges?: { x0: number; x1: number; x2: number; height: number }[];
  /** Amplitude of the ripple (m) and its wavelength; `shift`: where its pattern's origin is (a terrain moved keeps
   * its ripple where it was). */
  ripple?: { amplitude: number; wavelength: number; shift?: [number, number] };
  /** The ground stops (its sides drop away) past these x and z bounds. */
  extent: { min: [number, number]; max: [number, number] };
  /** From x on, the ground stays above this height (its troughs filled smoothly over
   * MINIMUM_BLEND): ground below the tank's floor leaves a hole under the water there, which
   * the renderer sees through to the plain floor as a pale patch. Over MINIMUM_FADE before x
   * the ground eases from its own height to the filled one, so it does not step there. */
  minimum?: { height: number; x: number };
}

/** How softly a Terrain's minimum fills its troughs (m): a smooth max this wide. */
const MINIMUM_BLEND = 0.03;
/** Over how far (m) before its x a Terrain's minimum eases in. (It used to rise into place
 * from a meter lower over half a meter: where that crossed the sea bed it stood out as a
 * small, steep step -- a straight line across the open sea's floor.) */
const MINIMUM_FADE = 1.0;
const smoothMax = (a: number, b: number, k: number) => {
  const h = Math.max(k - Math.abs(a - b), 0) / k;
  return Math.max(a, b) + h * h * k * 0.25;
};

export type SolidShape = (
  | { kind: "box"; min: Vec3; max: Vec3; /** Rounded edges, in meters. */ round?: number }
  /** A cylinder along y, from y0 to y1. */
  | { kind: "cylinder"; center: [number, number]; radius: number; y0: number; y1: number }
  | { kind: "sphere"; center: Vec3; radius: number }
  | { kind: "terrain"; terrain: Terrain }
) & {
  /** Default: concrete. */
  material?: MaterialKey;
  /** Hidden from the renderer's rays (the sim still collides with it): a stand-in for a mesh the path tracer
   * draws in its place (Scene.dressing), which would otherwise show through it. */
  hidden?: boolean;
};

const smoothstep = (a: number, b: number, x: number) => {
  const t = Math.min(Math.max((x - a) / (b - a), 0), 1);
  return t * t * (3 - 2 * t);
};
export function profileAt(points: [number, number][], x: number): number {
  if (points.length === 0) return 0;
  let h = points[0]![1];
  for (let i = 0; i + 1 < points.length; i++) h += (points[i + 1]![1] - points[i]![1]) * smoothstep(points[i]![0], points[i + 1]![0], x);
  return h;
}
// The ripple's three directions (unit-ish, irrational ratios so it does not visibly repeat).
const RIPPLE: [number, number, number][] = [
  [0.83, 0.56, 0.0],
  [-0.39, 0.92, 1.7],
  [0.97, -0.24, 4.1],
];
/** The terrain's height at (x, z). */
export function terrainHeight(t: Terrain, x: number, z: number): number {
  let h = profileAt(t.alongX, x) + profileAt(t.alongZ ?? [], z);
  for (const m of t.mounds ?? []) h += m.height * Math.exp(-((x - m.x) ** 2 + (z - m.z) ** 2) / (m.radius * m.radius));
  for (const r of t.ridges ?? []) h += r.height * (smoothstep(r.x0, r.x1, x) - smoothstep(r.x1, r.x2, x));
  if (t.ripple) {
    const k = (2 * Math.PI) / t.ripple.wavelength;
    const [sx, sz] = t.ripple.shift ?? [0, 0];
    for (const [a, b, phase] of RIPPLE) h += (t.ripple.amplitude / 3) * Math.sin(k * (a * (x - sx) + b * (z - sz)) + phase);
  }
  if (t.minimum) h += (smoothMax(h, t.minimum.height, MINIMUM_BLEND) - h) * smoothstep(t.minimum.x - MINIMUM_FADE, t.minimum.x, x);
  return h;
}
/** 1 / the steepest slope's secant: scales height differences into a distance bound. */
function terrainLipschitz(t: Terrain): number {
  let steepest = 0;
  const [x0, z0] = t.extent.min;
  const [x1, z1] = t.extent.max;
  const n = 200;
  const e = 1e-3;
  for (let i = 0; i <= n; i++)
    for (let j = 0; j <= n; j++) {
      const x = x0 + ((x1 - x0) * i) / n;
      const z = z0 + ((z1 - z0) * j) / n;
      const gx = (terrainHeight(t, x + e, z) - terrainHeight(t, x - e, z)) / (2 * e);
      const gz = (terrainHeight(t, x, z + e) - terrainHeight(t, x, z - e)) / (2 * e);
      steepest = Math.max(steepest, Math.hypot(gx, gz));
    }
  // A little margin for slopes between the samples.
  return 1 / Math.sqrt(1 + (steepest * 1.2) ** 2);
}
function terrainTop(t: Terrain): number {
  let top = -Infinity;
  const [x0, z0] = t.extent.min;
  const [x1, z1] = t.extent.max;
  for (let i = 0; i <= 100; i++) for (let j = 0; j <= 100; j++) top = Math.max(top, terrainHeight(t, x0 + ((x1 - x0) * i) / 100, z0 + ((z1 - z0) * j) / 100));
  return top + (t.ripple?.amplitude ?? 0);
}
const lipschitz = new WeakMap<Terrain, number>();
function terrainScale(t: Terrain): number {
  let k = lipschitz.get(t);
  if (k === undefined) lipschitz.set(t, (k = terrainLipschitz(t)));
  return k;
}
function terrainSdf(t: Terrain, p: readonly [number, number, number]): number {
  const above = (p[1] - terrainHeight(t, p[0], p[2])) * terrainScale(t);
  // Past its extent the ground ends in vertical sides.
  const qx = Math.max(t.extent.min[0] - p[0], p[0] - t.extent.max[0]);
  const qz = Math.max(t.extent.min[1] - p[2], p[2] - t.extent.max[1]);
  return Math.max(above, qx, qz);
}

export interface SolidSpec {
  shapes: SolidShape[];
  /** Cut out of every shape (pipes through a slab, doorways through a wall). */
  holes?: SolidShape[];
}

export interface SolidField {
  /** Signed distance at p (meters; negative inside). Exact for single shapes, a bound
   * otherwise -- enough for apertures and collisions, which need its sign and gradient. */
  sdf: (p: readonly [number, number, number]) => number;
  /** WGSL defining `fn sceneSdf(p: vec3f) -> f32`. */
  wgsl: string;
  /** WGSL for the renderer: `fn visibleSdf(p: vec3f) -> f32` (sceneSdf without the hidden shapes: what rays
   * hit), `fn sceneMaterial(p: vec3f) -> u32` (the nearest visible shape's),
   * `fn materialOf(id: u32) -> SolidMaterial` and SOLID_LO/SOLID_HI, the shapes' bounds
   * (rays that miss them skip the search). Needs the renderer's SolidMaterial struct. */
  renderWgsl: string;
}

function bounds(s: SolidShape): [Vec3, Vec3] {
  if (s.kind === "box") return [s.min, s.max];
  if (s.kind === "sphere") return [s.center.map((c) => c - s.radius) as Vec3, s.center.map((c) => c + s.radius) as Vec3];
  if (s.kind === "terrain") return [[s.terrain.extent.min[0], -1, s.terrain.extent.min[1]], [s.terrain.extent.max[0], terrainTop(s.terrain), s.terrain.extent.max[1]]];
  return [
    [s.center[0] - s.radius, s.y0, s.center[1] - s.radius],
    [s.center[0] + s.radius, s.y1, s.center[1] + s.radius],
  ];
}

function shapeSdf(s: SolidShape, p: readonly [number, number, number]): number {
  if (s.kind === "sphere") return Math.hypot(p[0] - s.center[0], p[1] - s.center[1], p[2] - s.center[2]) - s.radius;
  if (s.kind === "terrain") return terrainSdf(s.terrain, p);
  if (s.kind === "box") {
    const r = s.round ?? 0;
    const q = [0, 1, 2].map((a) => Math.abs(p[a]! - (s.min[a]! + s.max[a]!) / 2) - ((s.max[a]! - s.min[a]!) / 2 - r));
    const outside = Math.hypot(...q.map((v) => Math.max(v, 0)));
    return outside + Math.min(Math.max(q[0]!, q[1]!, q[2]!), 0) - r;
  }
  const radial = Math.hypot(p[0] - s.center[0], p[2] - s.center[1]) - s.radius;
  const axial = Math.abs(p[1] - (s.y0 + s.y1) / 2) - (s.y1 - s.y0) / 2;
  return Math.hypot(Math.max(radial, 0), Math.max(axial, 0)) + Math.min(Math.max(radial, axial), 0);
}

const f = (v: number) => (Number.isInteger(v) ? `${v}.0` : `${v}`);
const v3 = (v: readonly number[]) => `vec3f(${v.map(f).join(", ")})`;

function shapeWgsl(s: SolidShape): string {
  if (s.kind === "box") {
    const r = s.round ?? 0;
    const center = s.min.map((m, a) => (m + s.max[a]!) / 2);
    const half = s.min.map((m, a) => (s.max[a]! - m) / 2 - r);
    return `sdBox(p - ${v3(center)}, ${v3(half)}, ${f(r)})`;
  }
  if (s.kind === "sphere") return `(length(p - ${v3(s.center)}) - ${f(s.radius)})`;
  if (s.kind === "terrain") return `terrain${terrains.indexOf(s.terrain)}(p)`;
  return `sdCylinderY(p, vec2f(${f(s.center[0])}, ${f(s.center[1])}), ${f(s.radius)}, ${f(s.y0)}, ${f(s.y1)})`;
}

// The terrains of the field being written (shapeWgsl names each by its index here).
let terrains: Terrain[] = [];

function profileWgsl(points: [number, number][], x: string): string {
  if (points.length === 0) return "0.0";
  return [f(points[0]![1]), ...points.slice(0, -1).map((q, i) => `${f(points[i + 1]![1] - q[1])} * smoothstep(${f(q[0])}, ${f(points[i + 1]![0])}, ${x})`)].join(" + ");
}
function terrainWgsl(t: Terrain, i: number): string {
  const k = t.ripple ? (2 * Math.PI) / t.ripple.wavelength : 0;
  const mounds = (t.mounds ?? []).map((m) => `  h = h + ${f(m.height)} * exp(-dot(p.xz - vec2f(${f(m.x)}, ${f(m.z)}), p.xz - vec2f(${f(m.x)}, ${f(m.z)})) / ${f(m.radius * m.radius)});`);
  const ridges = (t.ridges ?? []).map((r) => `  h = h + ${f(r.height)} * (smoothstep(${f(r.x0)}, ${f(r.x1)}, p.x) - smoothstep(${f(r.x1)}, ${f(r.x2)}, p.x));`);
  const [sx, sz] = t.ripple?.shift ?? [0, 0];
  const ripple = t.ripple ? RIPPLE.map(([a, b, phase]) => `  h = h + ${f(t.ripple!.amplitude / 3)} * sin(${f(k)} * (${f(a)} * (p.x - ${f(sx)}) + ${f(b)} * (p.z - ${f(sz)})) + ${f(phase)});`) : [];
  const minimum = t.minimum
    ? [
        `  let gap = max(${f(MINIMUM_BLEND)} - abs(h - ${f(t.minimum.height)}), 0.0) / ${f(MINIMUM_BLEND)};`,
        `  let filled = max(h, ${f(t.minimum.height)}) + gap * gap * ${f(MINIMUM_BLEND * 0.25)};`,
        `  h = h + (filled - h) * smoothstep(${f(t.minimum.x - MINIMUM_FADE)}, ${f(t.minimum.x)}, p.x);`,
      ]
    : [];
  return `
fn terrainHeight${i}(p: vec3f) -> f32 {
  var h = ${profileWgsl(t.alongX, "p.x")} + ${profileWgsl(t.alongZ ?? [], "p.z")};
${[...mounds, ...ridges, ...ripple, ...minimum].join("\n")}
  return h;
}
fn terrain${i}(p: vec3f) -> f32 {
  let above = (p.y - terrainHeight${i}(p)) * ${f(terrainScale(t))};
  let q = max(vec2f(${f(t.extent.min[0])}, ${f(t.extent.min[1])}) - p.xz, p.xz - vec2f(${f(t.extent.max[0])}, ${f(t.extent.max[1])}));
  return max(above, max(q.x, q.y));
}`;
}

/** The field of `spec`: the union of its shapes minus the union of its holes. No spec: no
 * solids (a large positive constant, which the compiler folds away). */
export function solidField(spec?: SolidSpec): SolidField {
  const shapes = spec?.shapes ?? [];
  const holes = spec?.holes ?? [];
  terrains = [...new Set([...shapes, ...holes].flatMap((sh) => (sh.kind === "terrain" ? [sh.terrain] : [])))];
  const sdf = (p: readonly [number, number, number]) => {
    let d = 1e9;
    for (const s of shapes) d = Math.min(d, shapeSdf(s, p));
    for (const h of holes) d = Math.max(d, -shapeSdf(h, p));
    return d;
  };
  const body = [
    "  var d = 1e9;",
    ...shapes.map((s) => `  d = min(d, ${shapeWgsl(s)});`),
    ...holes.map((h) => `  d = max(d, -${shapeWgsl(h)});`),
    "  return d;",
  ].join("\n");
  const wgsl = /* wgsl */ `
fn sdBox(q: vec3f, half: vec3f, r: f32) -> f32 {
  let d = abs(q) - half;
  return length(max(d, vec3f(0.0))) + min(max(d.x, max(d.y, d.z)), 0.0) - r;
}
fn sdCylinderY(p: vec3f, center: vec2f, radius: f32, y0: f32, y1: f32) -> f32 {
  let d = vec2f(length(p.xz - center) - radius, abs(p.y - 0.5 * (y0 + y1)) - 0.5 * (y1 - y0));
  return length(max(d, vec2f(0.0))) + min(max(d.x, d.y), 0.0);
}
${terrains.map(terrainWgsl).join("\n")}
fn sceneSdf(p: vec3f) -> f32 {
${body}
}`;
  const seen = shapes.filter((sh) => !sh.hidden);
  const keys = [...new Set(seen.map((sh) => sh.material ?? "concrete"))];
  const lo = [0, 1, 2].map((a) => Math.min(...seen.map((sh) => bounds(sh)[0][a]!)));
  const hi = [0, 1, 2].map((a) => Math.max(...seen.map((sh) => bounds(sh)[1][a]!)));
  const visible =
    seen.length === shapes.length
      ? "  return sceneSdf(p);"
      : ["  var d = 1e9;", ...seen.map((sh) => `  d = min(d, ${shapeWgsl(sh)});`), ...holes.map((h) => `  d = max(d, -${shapeWgsl(h)});`), "  return d;"].join("\n");
  const renderWgsl = /* wgsl */ `
const SOLID_LO = ${seen.length ? v3(lo) : "vec3f(1e9)"};
const SOLID_HI = ${seen.length ? v3(hi) : "vec3f(-1e9)"};
fn visibleSdf(p: vec3f) -> f32 {
${visible}
}
fn sceneMaterial(p: vec3f) -> u32 {
  var best = 1e9;
  var id = 0u;
${seen.map((sh) => `  { let d = ${shapeWgsl(sh)}; if (d < best) { best = d; id = ${keys.indexOf(sh.material ?? "concrete")}u; } }`).join("\n")}
  return id;
}
fn materialOf(id: u32) -> SolidMaterial {
  switch (id) {
${keys
  .map((k, i) => {
    const m: SolidMaterial = MATERIALS[k];
    return `    case ${i}u: { return SolidMaterial(${PATTERNS[m.pattern]}u, ${v3(m.a)}, ${v3(m.b)}); }`;
  })
  .join("\n")}
    default: { return SolidMaterial(0u, vec3f(0.5), vec3f(0.5)); }
  }
}`;
  return { sdf, wgsl, renderWgsl };
}

/** Fraction of segment [a, b] where the field is negative, from its values at the ends. */
function fractionInside2(a: number, b: number): number {
  if (a < 0 && b < 0) return 1;
  if (a < 0) return a / (a - b);
  if (b < 0) return b / (b - a);
  return 0;
}

/** Fraction of a square where the field is negative, from its values at the corners in order
 * around it (Bridson's fraction_inside: the zero level set taken as straight across each
 * corner). */
export function fractionInside(c0: number, c1: number, c2: number, c3: number): number {
  let l = [c0, c1, c2, c3];
  const inside = l.filter((v) => v < 0).length;
  const rotate = () => (l = [l[1]!, l[2]!, l[3]!, l[0]!]);
  if (inside === 4) return 1;
  if (inside === 0) return 0;
  if (inside === 3) {
    while (l[0]! < 0) rotate();
    return 1 - 0.5 * (1 - fractionInside2(l[0]!, l[3]!)) * (1 - fractionInside2(l[0]!, l[1]!));
  }
  if (inside === 1) {
    while (l[0]! >= 0) rotate();
    return 0.5 * fractionInside2(l[0]!, l[3]!) * fractionInside2(l[0]!, l[1]!);
  }
  while (l[0]! >= 0 || !(l[1]! < 0 || l[2]! < 0)) rotate();
  if (l[1]! < 0) return 0.5 * (fractionInside2(l[0]!, l[3]!) + fractionInside2(l[1]!, l[2]!));
  // Diagonal: the centre's sign decides whether the two inside corners join.
  if (l[0]! + l[1]! + l[2]! + l[3]! < 0) {
    const a = 0.5 * (1 - fractionInside2(l[0]!, l[3]!)) * (1 - fractionInside2(l[2]!, l[3]!));
    const b = 0.5 * (1 - fractionInside2(l[0]!, l[1]!)) * (1 - fractionInside2(l[2]!, l[1]!));
    return 1 - a - b;
  }
  return 0.5 * fractionInside2(l[0]!, l[1]!) * fractionInside2(l[0]!, l[3]!) + 0.5 * fractionInside2(l[2]!, l[1]!) * fractionInside2(l[2]!, l[3]!);
}

/** WGSL `fractionInside(c: vec4f) -> f32`: the same, for the kernels. */
export const FRACTION_INSIDE_WGSL = /* wgsl */ `
fn fractionInside2(a: f32, b: f32) -> f32 {
  if (a < 0.0 && b < 0.0) { return 1.0; }
  if (a < 0.0) { return a / (a - b); }
  if (b < 0.0) { return b / (b - a); }
  return 0.0;
}
fn fractionInside(c: vec4f) -> f32 {
  var l = c;
  let inside = dot(vec4f(l < vec4f(0.0)), vec4f(1.0));
  if (inside == 4.0) { return 1.0; }
  if (inside == 0.0) { return 0.0; }
  if (inside == 3.0) {
    for (var k = 0; k < 3 && l.x < 0.0; k = k + 1) { l = l.yzwx; }
    return 1.0 - 0.5 * (1.0 - fractionInside2(l.x, l.w)) * (1.0 - fractionInside2(l.x, l.y));
  }
  if (inside == 1.0) {
    for (var k = 0; k < 3 && l.x >= 0.0; k = k + 1) { l = l.yzwx; }
    return 0.5 * fractionInside2(l.x, l.w) * fractionInside2(l.x, l.y);
  }
  for (var k = 0; k < 3 && (l.x >= 0.0 || !(l.y < 0.0 || l.z < 0.0)); k = k + 1) { l = l.yzwx; }
  if (l.y < 0.0) { return 0.5 * (fractionInside2(l.x, l.w) + fractionInside2(l.y, l.z)); }
  if (l.x + l.y + l.z + l.w < 0.0) {
    let a = 0.5 * (1.0 - fractionInside2(l.x, l.w)) * (1.0 - fractionInside2(l.z, l.w));
    let b = 0.5 * (1.0 - fractionInside2(l.x, l.y)) * (1.0 - fractionInside2(l.z, l.y));
    return 1.0 - a - b;
  }
  return 0.5 * fractionInside2(l.x, l.y) * fractionInside2(l.x, l.w) + 0.5 * fractionInside2(l.z, l.y) * fractionInside2(l.z, l.w);
}`;

/** The solids as the rigid world's statics (bodies.ts: moving bodies landing on and knocked against the set):
 * boxes as boxes (their rounding left out), cylinders and spheres as their bounding boxes, terrain as a height
 * field sampled every `dx` over [lo, hi] (x, z). Holes are left out. */
export function solidStatics(spec: SolidSpec, lo: [number, number], hi: [number, number], dx: number, friction = 0.5): StaticField[] {
  const out: StaticField[] = [];
  const boxOf = (a: Vec3, b: Vec3) => staticBox([(b[0] - a[0]) / 2, (b[1] - a[1]) / 2, (b[2] - a[2]) / 2], [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2], [0, 0, 0, 1], friction);
  for (const s of spec.shapes) {
    if (s.kind === "box") out.push(boxOf(s.min, s.max));
    else if (s.kind === "cylinder") out.push(boxOf([s.center[0] - s.radius, s.y0, s.center[1] - s.radius], [s.center[0] + s.radius, s.y1, s.center[1] + s.radius]));
    else if (s.kind === "sphere") out.push(boxOf([s.center[0] - s.radius, s.center[1] - s.radius, s.center[2] - s.radius], [s.center[0] + s.radius, s.center[1] + s.radius, s.center[2] + s.radius]));
    else {
      const nx = Math.max(2, Math.ceil((hi[0] - lo[0]) / dx) + 1), nz = Math.max(2, Math.ceil((hi[1] - lo[1]) / dx) + 1);
      const ddx = (hi[0] - lo[0]) / (nx - 1), ddz = (hi[1] - lo[1]) / (nz - 1);
      const h = new Float32Array(nx * nz);
      for (let j = 0; j < nz; j++) for (let i = 0; i < nx; i++) h[j * nx + i] = terrainHeight(s.terrain, lo[0] + i * ddx, lo[1] + j * ddz);
      out.push(staticHeightfield(nx, nz, ddx, ddz, h, [lo[0], 0, lo[1]], friction));
    }
  }
  return out;
}
