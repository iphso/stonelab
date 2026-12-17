import { swellWgsl, type Ocean } from "./ocean.js";

/**
 * The open sea beyond a scene (scene.sea): a still level, and optionally waves -- a spectrum
 * of them (ocean.ts) -- coming in from beyond the tank's sea sides (`sides`: by default its
 * x = 0 side only; all four for a patch of open ocean).
 *
 * The swell is generated in a relaxation zone (Jacobsen, Fuhrman & Fredsoe 2012, "A wave
 * generation toolbox for the open-source CFD library"): over the first `zone` meters in from
 * the nearest sea side, each particle's velocity is blended towards the waves' orbital
 * velocity, fully at the side and not at all at the zone's end (weight (e^(c^3.5) - 1) /
 * (e - 1), c = 1 - d / zone). The water there moves as the waves do, so they run on from it
 * into the scene; waves coming back off a beach, or leaving through a side downwave, are
 * damped in the same zone.
 *
 * The renderer draws the same waves as the open sea outside the tank, so the simulated
 * water continues into it instead of ending at the tank's side.
 */

export interface Sea {
  /** Still water level (m). */
  level: number;
  /** The tank's sides the sea lies beyond. Default: x0 only. */
  sides?: Partial<Record<"x0" | "x1" | "z0" | "z1", boolean>>;
  /** The sea bed's height under the wave zone (depth = level - floor). */
  floor: number;
  /** False: the sea is drawn bottomless -- the tank's floor too -- as the open ocean is to the
   * eye (the simulated depth is a model's, far shallower than the sea it stands for). */
  bed?: boolean;
  /** The tank roams the sea: a window onto it, moved by whole cells (roam.ts; FlipSolver
   * shiftWindow) to follow the camera. Needs waves, the narrow band, and no solids. */
  roam?: boolean;
  waves?: {
    /** Significant wave height (m): four times the surface's standard deviation, about the
     * mean height of the highest third of the waves, crest to trough. */
    height: number;
    /** Peak period (s): the period of the waves carrying the most energy. */
    period: number;
    /** Length of the relaxation zone in from each sea side (m). */
    zone: number;
    /** Way the waves travel, radians from +x towards +z. Default 0. */
    direction?: number;
    /** Directional spreading exponent s, in cos^(2s) of half the angle: higher is narrower,
     * a swell from far off. Default 12. */
    spread?: number;
    /** JONSWAP peak enhancement (1: a fully developed sea; default 3.3). */
    peakedness?: number;
    /** Discrete swell waves the solver drives (default 16). */
    components?: number;
    /** Scales the rendered detail's energy. Default 1. */
    detail?: number;
    seed?: number;
  };
}

/** Wavenumber for angular frequency w in depth d (w^2 = g k tanh(k d), by Newton). */
export function waveNumber(omega: number, depth: number, gravity: number): number {
  let k = (omega * omega) / gravity; // deep water
  for (let i = 0; i < 50; i++) {
    const t = Math.tanh(k * depth);
    const f = gravity * k * t - omega * omega;
    const df = gravity * t + gravity * k * depth * (1 - t * t);
    const next = k - f / df;
    if (Math.abs(next - k) < 1e-12 * k) return next;
    k = next;
  }
  return k;
}

const f = (v: number) => (Number.isInteger(v) ? `${v}.0` : `${v}`);

/** The binding the solver's wave generation reads the wakes' departure from the swell at
 * (seaRelaxWgsl): high, clear of every kernel's own. */
export const SEA_DEPARTURE_BINDING = 24;

/** The wakes round the tank as its wave generation sees them (wakes.ts writes it, the solver's
 * relaxation zone reads it): per cell of the tank's footprint, the wakes' height, surface
 * velocity (x, z) and rate of rise; m and m/s. Zero -- just the swell -- until written. */
export function createSeaDeparture(device: GPUDevice, nx: number, nz: number): GPUTexture {
  return device.createTexture({
    label: "sea departure",
    size: [nx, nz],
    format: "rgba32float",
    usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
  });
}

/** WGSL `fn seaDepartureAt(xz: vec2f) -> vec4f`: the wakes' departure from the swell
 * (createSeaDeparture), bilinear between the tank's cell centres -- `departure`, their size and
 * counts --, read at SEA_DEPARTURE_BINDING (bound with withSeaDeparture); or none. Only in the
 * kernels that call seaRelax: the kit's bucketing takes the next binding after the highest a
 * shader declares, so it can't be in the prelude. */
export function seaDepartureWgsl(departure: { dx: number; dims: [number, number] } | null): string {
  if (!departure) return `fn seaDepartureAt(xz: vec2f) -> vec4f { return vec4f(0.0); }`;
  return /* wgsl */ `
@group(0) @binding(${SEA_DEPARTURE_BINDING}) var seaDeparture: texture_2d<f32>;
fn seaDepartureAt(xz: vec2f) -> vec4f {
  let u = xz / ${f(departure.dx)} - vec2f(0.5);
  let i = vec2i(floor(u));
  let t = u - floor(u);
  let hi = vec2i(${departure.dims[0] - 1}, ${departure.dims[1] - 1});
  let a = textureLoad(seaDeparture, clamp(i, vec2i(0), hi), 0);
  let b = textureLoad(seaDeparture, clamp(i + vec2i(1, 0), vec2i(0), hi), 0);
  let c = textureLoad(seaDeparture, clamp(i + vec2i(0, 1), vec2i(0), hi), 0);
  let d = textureLoad(seaDeparture, clamp(i + vec2i(1, 1), vec2i(0), hi), 0);
  return mix(mix(a, b, t.x), mix(c, d, t.x), t.y);
}`;
}

/** A bind list with the sea departure appended at SEA_DEPARTURE_BINDING (null: none). */
export function withSeaDeparture<T>(list: readonly T[], departure: GPUTextureView | null): (T | GPUTextureView | null)[] {
  if (!departure) return [...list];
  if (list.length > SEA_DEPARTURE_BINDING) throw new Error("sea departure binding clashes");
  return [...list, ...Array<null>(SEA_DEPARTURE_BINDING - list.length).fill(null), departure];
}

/** The sea's sides as a bitmask, as ShaderConfig.open's: bit 0 x0, 2 z0, 3 x1, 5 z1. */
export function seaSides(sea: Sea | undefined): number {
  if (!sea) return 0;
  const s = sea.sides ?? { x0: true };
  return (s.x0 ? 1 : 0) | (s.z0 ? 4 : 0) | (s.x1 ? 8 : 0) | (s.z1 ? 32 : 0);
}

/** WGSL `fn seaInward(xz: vec2f) -> f32`: how far in from the nearest of the sea's sides
 * (`sides`, seaSides) a point is, negative outside them; 1e9 without any. `domain`: a WGSL
 * vec2f expression, the tank's size in x and z. */
export function seaInwardWgsl(sides: number, domain: string): string {
  const terms = [
    sides & 1 ? `  d = min(d, xz.x);` : "",
    sides & 8 ? `  d = min(d, (${domain}).x - xz.x);` : "",
    sides & 4 ? `  d = min(d, xz.y);` : "",
    sides & 32 ? `  d = min(d, (${domain}).y - xz.y);` : "",
  ].filter(Boolean);
  return /* wgsl */ `
fn seaInward(xz: vec2f) -> f32 {
  var d = 1e9;
${terms.join("\n")}
  return d;
}`;
}

/** No sea: nothing relaxed, nowhere in a zone. */
export const NO_SEA_RELAX_WGSL = `fn seaRelax(p: vec3f, v: vec3f, wake: vec4f) -> vec3f { return v; }
fn seaCalm(p: vec3f) -> f32 { return 1.0; }
fn seaSurfaceAt(xz: vec2f) -> f32 { return 0.0; }
fn seaVelocityAt(p: vec3f) -> vec3f { return vec3f(0.0); }`;

/** WGSL for the solver (needs `params.time`): `fn seaRelax(p: vec3f, v: vec3f) -> vec3f`, a
 * particle's velocity blended towards the swell in the relaxation zone (unchanged without
 * waves), and `fn seaCalm(p: vec3f) -> f32`: 0 in the zone's outer half, rising to 1 at its
 * inner edge -- where white water may form (the zone's forcing reads as breaking crests) --,
 * and the waves themselves: `fn seaSurfaceAt(xz: vec2f) -> f32`, the surface's height, and
 * `fn seaVelocityAt(p: vec3f) -> vec3f`, the water's velocity (as at the surface, above it).
 * `sides`: seaSides; `domain`: the tank's size in x and z. seaRelax's `wake`: the wakes'
 * departure from the swell there (seaDepartureWgsl), relaxed towards too. */
export function seaRelaxWgsl(ocean: Ocean | null, sides: number, domain: [number, number]): string {
  if (!ocean) return NO_SEA_RELAX_WGSL;
  return /* wgsl */ `
${swellWgsl(ocean, "params.seaOrigin")}
${seaInwardWgsl(sides, `vec2f(${f(domain[0])}, ${f(domain[1])})`)}
fn seaCalm(p: vec3f) -> f32 { return smoothstep(${f(ocean.zone * 0.5)}, ${f(ocean.zone)}, seaInward(p.xz)); }
fn seaSurfaceAt(xz: vec2f) -> f32 { return ${f(ocean.level)} + swellRamp(params.time) * swellHeight(xz, params.time); }
fn seaVelocityAt(p: vec3f) -> vec3f {
  let ramp = swellRamp(params.time);
  // Height above the bed, no higher than the surface.
  let zb = clamp(p.y - ${f(ocean.floor)}, 0.0, ${f(ocean.depth)} + ramp * swellHeight(p.xz, params.time));
  return ramp * swellVelocity(p.xz, zb, params.time);
}
fn seaRelax(p: vec3f, v: vec3f, wake: vec4f) -> vec3f {
  let d = seaInward(p.xz);
  if (d >= ${f(ocean.zone)}) { return v; }
  let c = 1.0 - max(d, 0.0) / ${f(ocean.zone)};
  let weight = (exp(pow(c, 3.5)) - 1.0) / ${f(Math.E - 1)};
  // Towards the waves and the wakes on them: the wakes' surface velocity the same all the
  // way down (they are long beside the tank's depth), their rise falling to none at the bed.
  // (Nudging the surface's height towards the sea's as well -- the waves made here run 0.1-0.2 s
  // behind the swell's (npm run sea-spectrum -- --lags) -- put energy in and didn't help.)
  let surface = seaSurfaceAt(p.xz) + wake.x;
  let rise = wake.w * clamp((p.y - ${f(ocean.floor)}) / max(surface - ${f(ocean.floor)}, 1e-3), 0.0, 1.0);
  return mix(v, seaVelocityAt(p) + vec3f(wake.y, rise, wake.z), weight);
}`;
}
