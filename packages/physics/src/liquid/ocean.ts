import { createStorageBuffer, createUniformBuffer, Fft2D, type BoundKernel, type PipelineCache } from "webgpu-compute-kit";
import { waveNumber, type Sea } from "./sea.js";

/**
 * The open sea as a spectrum of waves (scene.sea.waves): a JONSWAP frequency spectrum
 * (Hasselmann et al. 1973) peaked at the scene's period, spread in direction about the way
 * the waves travel by cos^(2s) of half the angle (Longuet-Higgins et al. 1963; Mitsuyasu
 * 1975), scaled so its significant wave height is the scene's.
 *
 * It is split at a wavelength the simulation can carry (SWELL_CELLS cells):
 *
 * - The swell, longer than that: a few dozen discrete linear (Airy) waves, sampled from the
 *   spectrum in bands of equal energy, with finite-depth dispersion. The solver drives the
 *   tank's water towards exactly these waves in its relaxation zone (sea.ts), and the
 *   renderer and the sun pass draw exactly these waves outside it -- generated into each
 *   shader as constants (swellWgsl) -- so at the seam the simulated water and the open sea
 *   are the same waves.
 * - The detail, shorter: rendered only, as an ocean of Fourier components synthesized each
 *   frame by inverse FFT (Tessendorf 2001, "Simulating Ocean Water"), in DETAIL_CASCADES
 *   tiles of incommensurate size (a tile's repeats hide under the other's), each carrying its
 *   own band of the spectrum. The tiles repeat forever, so the sea needs no extent: it is
 *   wherever the camera looks. Their surface slopes go into a mipmapped texture with the
 *   mean square slope alongside; sampled at the pixel's footprint, what the mip averages away
 *   reappears as roughness -- a wider, dimmer sun glint far off -- rather than as aliasing
 *   (Bruneton, Neyret & Holzschuch 2010, "Real-time Realistic Ocean Lighting using Seamless
 *   Transitions from Geometry to BRDF").
 *
 * The whole sea repeats exactly every OCEAN_PERIOD meters: the swell's wavevectors lie on
 * the lattice of that period, and the detail tiles divide it. Positions are tank-relative;
 * a tank that roams the sea (scene.sea.roam) carries its place in the world as an origin,
 * which can then be wrapped to within one period without changing the sea -- so however far
 * the tank goes, the shaders see small numbers, and the waves keep their single-precision
 * accuracy. (The quantization moves no wave by more than half a percent in wavenumber.)
 */

/** The shortest swell, in simulation cells per wavelength: shorter waves are detail. */
const SWELL_CELLS = 8;
/** Swell components by default. */
const SWELL_COMPONENTS = 16;
/** Waves settle in over this many peak periods (no shock at the start). */
const RAMP_PERIODS = 2;
/** Surface tension over density (m^3/s^2): capillary waves, the shortest detail. */
const TENSION = 7.3e-5;

export const DETAIL_SIZE = 256;
export const DETAIL_CASCADES = 2;
/** Tile sizes, in shortest-swell wavelengths: incommensurate. */
const CASCADE_TILE = [9.7, 2.3];
/** The sea's period (m), in x and z (see the file comment). */
export const OCEAN_PERIOD = 256;

/** An origin (x, z) wrapped to within one OCEAN_PERIOD: the same sea, and a small number. */
export function wrapOrigin(origin: readonly [number, number]): [number, number] {
  const wrap = (v: number) => v - OCEAN_PERIOD * Math.floor(v / OCEAN_PERIOD);
  return [wrap(origin[0]), wrap(origin[1])];
}

const gcd = (a: number, b: number): number => (b === 0 ? a : gcd(b, a % b));

const smoothstep = (a: number, b: number, x: number) => {
  const t = Math.min(Math.max((x - a) / (b - a), 0), 1);
  return t * t * (3 - 2 * t);
};

/** Deterministic random numbers (mulberry32). */
function random(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussian(rand: () => number): number {
  return Math.sqrt(-2 * Math.log(Math.max(rand(), 1e-12))) * Math.cos(2 * Math.PI * rand());
}

/** One swell component: eta = amplitude cos(k . x - omega t + phase). */
export interface SwellWave {
  kx: number;
  kz: number;
  omega: number;
  amplitude: number;
  phase: number;
}

export interface Ocean {
  level: number;
  /** The sea bed under the relaxation zone; depth = level - floor. */
  floor: number;
  depth: number;
  /** The relaxation zone's length (the longest side's, with zoneSides), and per side (x0, x1, z0, z1). */
  zone: number;
  zoneSides: [number, number, number, number];
  /** sea.waves.zoneProfile (default 3.5). */
  zoneProfile: number;
  /** Seconds over which the waves grow to full height. */
  ramp: number;
  swell: SwellWave[];
  /** The wavenumber (rad/m) between swell and detail. */
  kCut: number;
  /** Detail tile sizes (m). */
  tiles: number[];
  gravity: number;
  peakOmega: number;
  /** Detail's spectrum per unit area of wavenumber, at (kx, kz): sum over a tile's lattice
   * times its cell area gives its variance. */
  detailSpectrum: (kx: number, kz: number) => number;
  /** The variance of the full spectrum and of the swell (m^2). */
  variance: { total: number; swell: number };
  seed: number;
  detail: number;
  /** The way the waves travel (radians from +x towards +z), and the wind behind them (m/s; 0: none). */
  direction: number;
  wind: number;
  /** Choppiness (sea.waves.chop): the swell's horizontal displacement, a multiple of its height. */
  chop: number;
  /** sea.waves.settle (s), or undefined. */
  settle?: number;
  /** The renderer's seam width (sea.waves.seam), or undefined for its default. */
  seam?: number;
  /** Per-side seam widths (sea.waves.seamSides: x0, x1, z0, z1), or undefined. */
  seamSides?: [number, number, number, number];
}

/** Angular frequency of a wave of wavenumber k in depth d, with surface tension. */
export function dispersion(k: number, depth: number, gravity: number): number {
  return Math.sqrt((gravity * k + TENSION * k * k * k) * Math.tanh(k * depth));
}

/** The scene's ocean at simulation cell size dx, or null without waves. */
export function oceanOf(sea: Sea, gravity: number, dx: number): Ocean | null {
  const w = sea.waves;
  if (!w) return null;
  const depth = sea.level - sea.floor;
  const peakOmega = (2 * Math.PI) / w.period;
  const gamma = w.peakedness ?? 3.3;
  const theta0 = w.direction ?? 0;
  const spread = w.spread ?? 12;
  const seed = w.seed ?? 1;
  // JONSWAP at alpha = 1; scaled below.
  const jonswap = (omega: number) => {
    if (omega <= 0) return 0;
    const sigma = omega <= peakOmega ? 0.07 : 0.09;
    const r = Math.exp(-((omega - peakOmega) ** 2) / (2 * sigma * sigma * peakOmega * peakOmega));
    return gravity * gravity * omega ** -5 * Math.exp(-1.25 * (peakOmega / omega) ** 4) * gamma ** r;
  };
  const integrate = (f: (x: number) => number, a: number, b: number, n = 4000) => {
    const h = (b - a) / n;
    let s = f(a) + f(b);
    for (let i = 1; i < n; i++) s += f(a + i * h) * (i % 2 ? 4 : 2);
    return (s * h) / 3;
  };
  const omegaMax = peakOmega * 80;
  const alpha = (w.height * w.height) / 16 / integrate(jonswap, 0.2 * peakOmega, omegaMax, 20000);
  const S = (omega: number) => alpha * jonswap(omega);
  // Spreading: cos^(2s)(theta / 2), normalized over the circle.
  const spreadNorm = 1 / integrate((t) => Math.cos(t / 2) ** (2 * spread), -Math.PI, Math.PI, 2000);
  const D = (theta: number) => {
    let d = theta - theta0;
    d = Math.atan2(Math.sin(d), Math.cos(d));
    return spreadNorm * Math.cos(d / 2) ** (2 * spread);
  };

  const kCut = (2 * Math.PI) / (SWELL_CELLS * dx);
  // Share of the spectrum at wavenumber k that is detail (the rest is swell).
  const detailShare = (k: number) => smoothstep(0.8 * kCut, 1.25 * kCut, k);
  const kOf = (omega: number) => waveNumber(omega, depth, gravity);

  // Swell: bands of equal energy in frequency, a component at a random point in each.
  const rand = random(seed);
  const count = w.components ?? SWELL_COMPONENTS;
  const omegaLo = 0.4 * peakOmega;
  const omegaHi = dispersion(1.25 * kCut, depth, gravity);
  const steps = 4000;
  const cumulative = new Float64Array(steps + 1);
  for (let i = 1; i <= steps; i++) {
    const o = omegaLo + ((omegaHi - omegaLo) * (i - 0.5)) / steps;
    cumulative[i] = cumulative[i - 1]! + (S(o) * (1 - detailShare(kOf(o))) * (omegaHi - omegaLo)) / steps;
  }
  const swellVariance = cumulative[steps]!;
  const invert = (table: Float64Array, u: number, lo: number, hi: number) => {
    const target = u * table[table.length - 1]!;
    let i = 1;
    while (i < table.length - 1 && table[i]! < target) i++;
    const f = (target - table[i - 1]!) / Math.max(table[i]! - table[i - 1]!, 1e-30);
    return lo + ((hi - lo) * (i - 1 + f)) / (table.length - 1);
  };
  const thetaTable = new Float64Array(1001);
  for (let i = 1; i <= 1000; i++) thetaTable[i] = thetaTable[i - 1]! + D(theta0 - Math.PI + (2 * Math.PI * (i - 0.5)) / 1000);
  // Directions stratified too, in a shuffled order so frequency and direction don't correlate.
  const order = Array.from({ length: count }, (_, i) => i);
  for (let i = count - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [order[i], order[j]] = [order[j]!, order[i]!];
  }
  const swell: SwellWave[] = [];
  for (let i = 0; i < count; i++) {
    const omega = invert(cumulative, (i + 0.25 + 0.5 * rand()) / count, omegaLo, omegaHi);
    const theta = invert(thetaTable, (order[i]! + 0.25 + 0.5 * rand()) / count, theta0 - Math.PI, theta0 + Math.PI);
    // Onto the sea's lattice (OCEAN_PERIOD), and the frequency from the wavevector it lands on.
    const k0 = kOf(omega);
    const lattice = (2 * Math.PI) / OCEAN_PERIOD;
    let kx = Math.round((k0 * Math.cos(theta)) / lattice) * lattice;
    const kz = Math.round((k0 * Math.sin(theta)) / lattice) * lattice;
    if (kx === 0 && kz === 0) kx = lattice;
    const k = Math.hypot(kx, kz);
    const om = Math.sqrt(gravity * k * Math.tanh(k * depth));
    let phase = 2 * Math.PI * rand();
    if (w.focus) {
      // the phase that puts this crest at the focus then, and the random one drawn towards it
      const pf = om * w.focus.t - kx * w.focus.at[0] - kz * w.focus.at[1];
      const d = Math.atan2(Math.sin(phase - pf), Math.cos(phase - pf));
      phase = pf + (1 - w.focus.strength) * d;
    }
    swell.push({ kx, kz, omega: om, amplitude: Math.sqrt((2 * swellVariance) / count), phase });
  }

  // Detail, per unit wavenumber area: S(omega) D(theta) d(omega)/dk / k.
  const detailSpectrum = (kx: number, kz: number) => {
    const k = Math.hypot(kx, kz);
    if (k < 1e-6) return 0;
    const share = detailShare(k);
    if (share <= 0) return 0;
    const omega = dispersion(k, depth, gravity);
    const dk = 1e-4 * k;
    const cg = (dispersion(k + dk, depth, gravity) - dispersion(k - dk, depth, gravity)) / (2 * dk);
    return (S(omega) * D(Math.atan2(kz, kx)) * cg * share * (w.detail ?? 1)) / k;
  };
  const lambdaCut = (2 * Math.PI) / kCut;
  return {
    level: sea.level,
    floor: sea.floor,
    depth,
    zone: w.zoneSides ? Math.max(...w.zoneSides) : w.zone,
    zoneSides: w.zoneSides ? [...w.zoneSides] : [w.zone, w.zone, w.zone, w.zone],
    zoneProfile: w.zoneProfile ?? 3.5,
    ramp: RAMP_PERIODS * w.period,
    swell,
    kCut,
    tiles: cascadeTiles(lambdaCut),
    gravity,
    peakOmega,
    detailSpectrum,
    variance: { total: (w.height * w.height) / 16, swell: swellVariance },
    seed,
    detail: w.detail ?? 1,
    direction: theta0,
    wind: w.wind ?? 0,
    chop: w.chop ?? 0,
    ...(w.seam !== undefined ? { seam: w.seam } : {}),
    ...(w.seamSides !== undefined ? { seamSides: w.seamSides } : {}),
    ...(w.settle !== undefined ? { settle: w.settle } : {}),
  };
}

/** The detail tiles' sizes (m): near CASCADE_TILE wavelengths, each dividing OCEAN_PERIOD, by
 * counts with no common factor -- so the tiles never line up within the period. */
function cascadeTiles(lambdaCut: number): number[] {
  const counts: number[] = [];
  for (const t of CASCADE_TILE) {
    let n = Math.max(1, Math.round(OCEAN_PERIOD / (t * lambdaCut)));
    while (counts.some((m) => gcd(m, n) !== 1)) n++;
    counts.push(n);
  }
  return counts.map((n) => OCEAN_PERIOD / n);
}

/** A float literal for WGSL. */
const f = (v: number) => {
  const s = `${+v.toPrecision(8)}`;
  return /[.e]/.test(s) ? s : `${s}.0`;
};

/**
 * WGSL for the swell (null: a calm sea): `fn swellRamp(t) -> f32` (0 to 1 as the waves
 * grow), and, at horizontal position xz and time t, without the ramp:
 * `swellHeight(xz, t)` (above the still level), `swellGradient(xz, t)` (d eta / dx, dz),
 * `swellGradientFiltered(xz, t, footprint)` (each wave's tilt fading as it shrinks below a few
 * pixels: footprint, a pixel's width there in meters), `swellLaplacian(xz, t)`, and
 * `swellVelocity(xz, zb, t)` -- the waves' orbital velocity at height zb above the bed.
 * `origin`: a WGSL vec2f expression, the tank's place in the sea (wrapped, wrapOrigin), added
 * to every position.
 */
export function swellWgsl(ocean: Ocean | null, origin = "vec2f(0.0)"): string {
  if (!ocean || ocean.swell.length === 0) {
    return /* wgsl */ `
const SWELL_REACH: f32 = 0.0;
const SWELL_SIGMA: f32 = 0.0;
const SEA_WIND: vec3f = vec3f(1.0, 0.0, 0.0);
fn swellRamp(t: f32) -> f32 { return 0.0; }
fn swellHeight(xz: vec2f, t: f32) -> f32 { return 0.0; }
fn swellGradient(xz: vec2f, t: f32) -> vec2f { return vec2f(0.0); }
fn swellGradientFiltered(xz: vec2f, t: f32, footprint: f32) -> vec2f { return vec2f(0.0); }
fn swellLaplacian(xz: vec2f, t: f32) -> f32 { return 0.0; }
fn swellVelocity(xz: vec2f, zb: f32, t: f32) -> vec3f { return vec3f(0.0); }
fn swellFold(xz: vec2f, t: f32) -> f32 { return 1.0; }
fn swellRest(xz: vec2f, t: f32) -> vec2f { return xz; }`;
  }
  const linear = swellLinearWgsl(ocean, origin);
  if (!(ocean.chop > 0)) return `${linear}\nfn swellFold(xz: vec2f, t: f32) -> f32 { return 1.0; }\nfn swellRest(xz: vec2f, t: f32) -> vec2f { return xz; }`;
  // Choppy: the linear waves describe the water by where it rests (its circles' centres); the
  // surface at xz is that of the water whose rest position x0 is carried to xz.
  const rest = linear.replace(/fn swell(Height|Gradient|GradientFiltered|Laplacian|Velocity)\(/g, "fn swell$1Rest(");
  return /* wgsl */ `${rest}
// Choppy waves (sea.waves.chop): the water resting at x0 stands displaced sideways by
// -chop sum(k^ a sin(phase)) -- each wave's crest drawn in from both sides, its trough opened out
// (Tessendorf 2001, section 4.6) --, which is Gerstner's (1802) circling water at chop 1. Grows
// with the waves (swellRamp).
const SWELL_CHOP: f32 = ${f(ocean.chop)};
// The displacement of the water resting at x0, and its Jacobian less the identity (d/dx0; xx, xz,
// zz: it is symmetric), each wave's tilt fading as swellGradientFiltered's does past footprint.
struct SwellShift { d: vec2f, j: vec3f };
fn swellShift(x0: vec2f, t: f32, footprint: f32) -> SwellShift {
  var d = vec2f(0.0);
  var j = vec3f(0.0);
  for (var i = 0u; i < SWELL_N; i = i + 1u) {
    let k = SWELL_B[i].y;
    let wavelength = 6.2831853 / k;
    let a = SWELL_A[i].w * (1.0 - smoothstep(wavelength / 8.0, wavelength / 3.0, footprint));
    let theta = swellPhase(i, x0, t);
    let kv = SWELL_A[i].xy;
    d = d - kv * (a * sin(theta) / k);
    j = j - vec3f(kv.x * kv.x, kv.x * kv.y, kv.y * kv.y) * (a * cos(theta) / k);
  }
  let s = SWELL_CHOP * swellRamp(t);
  return SwellShift(d * s, j * s);
}
// The rest position of the water now at xz: Newton on x0 + d(x0) = xz, from xz. Where the surface
// folds over (a crest drawn past itself) there is more than one; the Jacobian is held invertible.
fn swellRest(xz: vec2f, t: f32) -> vec2f {
  var x0 = xz;
  for (var n = 0; n < 4; n = n + 1) {
    let sh = swellShift(x0, t, 0.0);
    let r = x0 + sh.d - xz;
    let a = 1.0 + sh.j.x;
    let c = 1.0 + sh.j.z;
    let det = max(a * c - sh.j.y * sh.j.y, 0.25);
    x0 = x0 - vec2f(c * r.x - sh.j.y * r.y, a * r.y - sh.j.y * r.x) / det;
  }
  return x0;
}
// A slope (d eta / d x0) at the rest position as the displaced surface's (d eta / d x): J^-1 g.
// Where it folds (det J <= 0) the slope is held steep but finite.
fn swellSlope(j: vec3f, g: vec2f) -> vec2f {
  let a = 1.0 + j.x;
  let c = 1.0 + j.z;
  let det = max(a * c - j.y * j.y, 0.15);
  return vec2f(c * g.x - j.y * g.y, a * g.y - j.y * g.x) / det;
}
fn swellHeight(xz: vec2f, t: f32) -> f32 { return swellHeightRest(swellRest(xz, t), t); }
fn swellGradient(xz: vec2f, t: f32) -> vec2f {
  let x0 = swellRest(xz, t);
  return swellSlope(swellShift(x0, t, 0.0).j, swellGradientRest(x0, t));
}
fn swellGradientFiltered(xz: vec2f, t: f32, footprint: f32) -> vec2f {
  let x0 = swellRest(xz, t);
  return swellSlope(swellShift(x0, t, footprint).j, swellGradientFilteredRest(x0, t, footprint));
}
fn swellLaplacian(xz: vec2f, t: f32) -> f32 { return swellLaplacianRest(swellRest(xz, t), t); }
// The water at xz moves as the water resting at x0 does (Gerstner's surface velocity is Airy's).
fn swellVelocity(xz: vec2f, zb: f32, t: f32) -> vec3f { return swellVelocityRest(swellRest(xz, t), zb, t); }
// How the surface at xz is squeezed: the Jacobian's determinant, 1 for flat water, falling to 0
// and below where a crest folds over -- where a wind sea breaks into whitecaps.
fn swellFold(xz: vec2f, t: f32) -> f32 {
  let j = swellShift(swellRest(xz, t), t, 0.0).j;
  return (1.0 + j.x) * (1.0 + j.z) - j.y * j.y;
}`;
}

/** swellWgsl's linear waves, at their rest positions. */
function swellLinearWgsl(ocean: Ocean, origin: string): string {
  const n = ocean.swell.length;
  const d = ocean.depth;
  return /* wgsl */ `
// The swell (ocean.ts): per wave (kx, kz, omega, amplitude) and (phase, k, 1 / sinh(k depth), 0).
const SWELL_N = ${n}u;
var<private> SWELL_A: array<vec4f, ${n}> = array<vec4f, ${n}>(${ocean.swell.map((s) => `vec4f(${f(s.kx)}, ${f(s.kz)}, ${f(s.omega)}, ${f(s.amplitude)})`).join(", ")});
var<private> SWELL_B: array<vec4f, ${n}> = array<vec4f, ${n}>(${ocean.swell
    .map((s) => {
      const k = Math.hypot(s.kx, s.kz);
      return `vec4f(${f(s.phase)}, ${f(k)}, ${f(1 / Math.sinh(k * d))}, 0.0)`;
    })
    .join(", ")});
// The swell never reaches further than this from the still level (all its waves' crests at once).
const SWELL_REACH: f32 = ${f(ocean.swell.reduce((s, w) => s + w.amplitude, 0))};
// The swell's standard deviation of height (m), and the wind: its way (x, z) and speed (m/s).
const SWELL_SIGMA: f32 = ${f(Math.sqrt(ocean.variance.swell))};
const SEA_WIND: vec3f = vec3f(${f(Math.cos(ocean.direction))}, ${f(Math.sin(ocean.direction))}, ${f(ocean.wind)});
fn swellRamp(t: f32) -> f32 { return smoothstep(0.0, ${f(ocean.ramp)}, t); }
fn swellPhase(i: u32, xz: vec2f, t: f32) -> f32 { return dot(SWELL_A[i].xy, xz + ${origin}) - SWELL_A[i].z * t + SWELL_B[i].x; }
fn swellHeight(xz: vec2f, t: f32) -> f32 {
  var h = 0.0;
  for (var i = 0u; i < SWELL_N; i = i + 1u) { h = h + SWELL_A[i].w * cos(swellPhase(i, xz, t)); }
  return h;
}
fn swellGradient(xz: vec2f, t: f32) -> vec2f {
  var g = vec2f(0.0);
  for (var i = 0u; i < SWELL_N; i = i + 1u) { g = g - SWELL_A[i].xy * (SWELL_A[i].w * sin(swellPhase(i, xz, t))); }
  return g;
}
fn swellGradientFiltered(xz: vec2f, t: f32, footprint: f32) -> vec2f {
  var g = vec2f(0.0);
  for (var i = 0u; i < SWELL_N; i = i + 1u) {
    let wavelength = 6.2831853 / SWELL_B[i].y;
    let fade = 1.0 - smoothstep(wavelength / 8.0, wavelength / 3.0, footprint);
    g = g - SWELL_A[i].xy * (SWELL_A[i].w * fade * sin(swellPhase(i, xz, t)));
  }
  return g;
}
fn swellLaplacian(xz: vec2f, t: f32) -> f32 {
  var l = 0.0;
  for (var i = 0u; i < SWELL_N; i = i + 1u) { l = l - SWELL_B[i].y * SWELL_B[i].y * SWELL_A[i].w * cos(swellPhase(i, xz, t)); }
  return l;
}
// Airy orbital velocity: horizontal a w cosh(k zb) / sinh(k d) cos(theta) along the wave,
// vertical a w sinh(k zb) / sinh(k d) sin(theta).
fn swellVelocity(xz: vec2f, zb: f32, t: f32) -> vec3f {
  var v = vec3f(0.0);
  for (var i = 0u; i < SWELL_N; i = i + 1u) {
    let theta = swellPhase(i, xz, t);
    let k = SWELL_B[i].y;
    let s = SWELL_A[i].w * SWELL_A[i].z * SWELL_B[i].z;
    let along = s * cosh(k * zb) * cos(theta) / k;
    v = v + vec3f(SWELL_A[i].x * along, s * sinh(k * zb) * sin(theta), SWELL_A[i].y * along);
  }
  return v;
}`;
}

const DETAIL_WG = 64;
/** How far (m) the swell map reaches out from the tank's sides (beyond, the swell is summed
 * where it is needed). */
const SWELL_MAP_REACH = 8;
/** Over how much of the swell map's edge (m) its heights hand over to the sum's (swellMapWgsl). */
const MAP_HANDOVER = 2;

/** Where the swell map lies: its lower corner (x, z), texel size (m), and size in texels. */
export interface SwellMapRect {
  min: [number, number];
  texel: number;
  dims: [number, number];
}

/** The swell map round a tank of horizontal size (x, z): a texel per shortest-swell eighth
 * wavelength. It reaches out past the low x side, both z sides, and the high x side when the
 * sea lies beyond it too (`sides`, sea.ts seaSides). */
export function swellMapRect(ocean: Ocean, domainX: number, domainZ: number, sides = 1): SwellMapRect {
  const texel = (2 * Math.PI) / ocean.kCut / 8;
  const min: [number, number] = [-SWELL_MAP_REACH, -SWELL_MAP_REACH];
  const highX = sides & 8 ? SWELL_MAP_REACH : 0;
  return { min, texel, dims: [Math.ceil((domainX + SWELL_MAP_REACH + highX) / texel), Math.ceil((domainZ + 2 * SWELL_MAP_REACH) / texel)] };
}

/** The open sea on the GPU, made each frame (see the file comment):
 *
 * - `swellMap`: the swell's height and gradient (unramped) round the tank, so a ray finding
 *   the surface takes a texture sample per step instead of summing every wave (swellMapWgsl).
 * - `texture`: the detail -- the spectrum advanced to time t, inverse-FFT'd to heights and
 *   slopes, written with its mips into a 2D array (a layer per cascade) of (curvature -- the
 *   height's Laplacian, which focuses sunlight onto the sea bed --, slope x, slope z, mean
 *   square slope). */
export class OceanSurface {
  readonly texture: GPUTexture;
  readonly swellMap: GPUTexture;
  readonly mapRect: SwellMapRect;
  private readonly swellKernel: BoundKernel;
  readonly sampler: GPUSampler;
  private readonly spectrum: GPUBuffer;
  private readonly data: GPUBuffer;
  private readonly params: GPUBuffer;
  private readonly fft: Fft2D;
  private readonly evolve: BoundKernel;
  private readonly assemble: BoundKernel;
  private readonly mips: BoundKernel[] = [];
  private readonly views: GPUTextureView[] = [];

  constructor(
    private readonly device: GPUDevice,
    private readonly pipelines: PipelineCache,
    readonly ocean: Ocean,
    domain: readonly [number, number, number],
    seaSides = 1,
  ) {
    const n = DETAIL_SIZE;
    this.mapRect = swellMapRect(ocean, domain[0], domain[2], seaSides);
    const layers = DETAIL_CASCADES;
    const cells = n * n * layers;
    // Per lattice point: h0(k) and conj(h0(-k)), then (kx, kz, omega, 0).
    const spectrum = new Float32Array(cells * 8);
    const rand = random(ocean.seed * 7919 + 17);
    const h0 = new Float32Array(cells * 2);
    // Each cascade carries a band of the spectrum, handing over to the next (finer) one, with
    // a smooth crossover, where its waves are down to four texels long (half its Nyquist).
    const split = ocean.tiles.slice(0, -1).map((L) => (Math.PI * n) / (2 * L));
    const band = (c: number, k: number) => {
      const above = c === 0 ? 1 : smoothstep(0.8 * split[c - 1]!, 1.25 * split[c - 1]!, k);
      const below = c === layers - 1 ? 1 : 1 - smoothstep(0.8 * split[c]!, 1.25 * split[c]!, k);
      return above * below;
    };
    const signed = (i: number) => (i < n / 2 ? i : i - n);
    for (let c = 0; c < layers; c++) {
      const L = ocean.tiles[c]!;
      const dk = (2 * Math.PI) / L;
      for (let r = 0; r < n; r++)
        for (let col = 0; col < n; col++) {
          const kx = signed(col) * dk;
          const kz = signed(r) * dk;
          const k = Math.hypot(kx, kz);
          // Below Nyquist only: a wave the tile can't hold would alias.
          const nyquist = (Math.PI * n) / L;
          const power = k > 0 && k < nyquist ? ocean.detailSpectrum(kx, kz) * band(c, k) * dk * dk : 0;
          const amp = Math.sqrt(power / 2);
          const i = (c * n + r) * n + col;
          h0[2 * i] = (gaussian(rand) / Math.SQRT2) * amp;
          h0[2 * i + 1] = (gaussian(rand) / Math.SQRT2) * amp;
          spectrum[8 * i + 4] = kx;
          spectrum[8 * i + 5] = kz;
          spectrum[8 * i + 6] = dispersion(k, ocean.depth, ocean.gravity);
        }
    }
    for (let c = 0; c < layers; c++)
      for (let r = 0; r < n; r++)
        for (let col = 0; col < n; col++) {
          const i = (c * n + r) * n + col;
          const j = (c * n + ((n - r) % n)) * n + ((n - col) % n);
          spectrum[8 * i] = h0[2 * i]!;
          spectrum[8 * i + 1] = h0[2 * i + 1]!;
          spectrum[8 * i + 2] = h0[2 * j]!;
          spectrum[8 * i + 3] = -h0[2 * j + 1]!;
        }
    this.spectrum = createStorageBuffer(device, spectrum.byteLength, 0, "ocean spectrum");
    device.queue.writeBuffer(this.spectrum, 0, spectrum);
    this.data = createStorageBuffer(device, cells * 16, 0, "ocean detail");
    this.params = createUniformBuffer(device, new ArrayBuffer(16), "ocean params");
    this.fft = new Fft2D(pipelines, this.data, { size: n, layers, element: "vec4f", inverse: true }, "ocean fft");
    const levels = Math.log2(n) + 1;
    this.texture = device.createTexture({
      label: "ocean detail",
      size: [n, n, layers],
      format: "rgba16float",
      mipLevelCount: levels,
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.sampler = device.createSampler({ addressModeU: "repeat", addressModeV: "repeat", magFilter: "linear", minFilter: "linear", mipmapFilter: "linear", maxAnisotropy: 16 });
    for (let l = 0; l < levels; l++) this.views.push(this.texture.createView({ dimension: "2d-array", baseMipLevel: l, mipLevelCount: 1 }));
    const pc = pipelines;
    this.evolve = pc.bind(pc.getPipeline("ocean evolve", evolveSource(n, layers)), [this.params, this.spectrum, this.data], "ocean evolve");
    this.assemble = pc.bind(pc.getPipeline("ocean assemble", assembleSource(n)), [this.data, this.views[0]!], "ocean assemble");
    this.swellMap = device.createTexture({
      label: "swell map",
      size: this.mapRect.dims,
      format: "rgba16float",
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.swellKernel = pc.bind(pc.getPipeline("swell map", swellMapSource(ocean, this.mapRect)), [this.params, this.swellMap.createView()], "swell map");
    const mip = pc.getPipeline("ocean mip", mipSource());
    for (let l = 1; l < levels; l++) this.mips.push(pc.bind(mip, [this.views[l - 1]!, this.views[l]!], `ocean mip ${l}`));
  }

  /** Writes this frame's time (simulated seconds), the waves' growth, and the tank's place in
   * the sea (wrapOrigin); before encode. */
  setTime(time: number, ramp: number, origin: readonly [number, number] = [0, 0]): void {
    this.device.queue.writeBuffer(this.params, 0, new Float32Array([time, ramp, origin[0], origin[1]]));
  }

  /** The synthesis, into a compute pass. */
  encode(pass: GPUComputePassEncoder): void {
    const n = DETAIL_SIZE;
    const pc = this.pipelines;
    pc.run(pass, this.swellKernel, Math.ceil(this.mapRect.dims[0] / 8), Math.ceil(this.mapRect.dims[1] / 8));
    pc.runLinear(pass, this.evolve, n * n * DETAIL_CASCADES, DETAIL_WG);
    this.fft.encode(pass);
    pc.run(pass, this.assemble, n / 8, n / 8, DETAIL_CASCADES);
    let size = n;
    for (const mip of this.mips) {
      size = Math.max(size >> 1, 1);
      pc.run(pass, mip, Math.ceil(size / 8), Math.ceil(size / 8), DETAIL_CASCADES);
    }
  }

  destroy(): void {
    for (const b of [this.spectrum, this.data, this.params]) b.destroy();
    this.texture.destroy();
    this.swellMap.destroy();
  }
}

/** Each lattice point's amplitude at time t: h(k, t) = h0(k) e^(-i w t) + conj(h0(-k)) e^(i w t)
 * (each pair a wave along k; the sum real), packed for one inverse FFT of two complex
 * signals into (curvature + i slope x, slope z): the slopes are i k h, the curvature
 * (Laplacian) -k^2 h. */
function evolveSource(n: number, layers: number): string {
  return /* wgsl */ `
@group(0) @binding(0) var<uniform> params: vec4f;
@group(0) @binding(1) var<storage, read> spectrum: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> data: array<vec4f>;
fn cmul(a: vec2f, b: vec2f) -> vec2f { return vec2f(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
@compute @workgroup_size(${DETAIL_WG})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let i = gid.x + gid.y * nwg.x * ${DETAIL_WG}u;
  if (i >= ${n * n * layers}u) { return; }
  let s = spectrum[2u * i];
  let k = spectrum[2u * i + 1u];
  let phase = k.z * params.x;
  let e = vec2f(cos(phase), -sin(phase));
  let h = (cmul(s.xy, e) + cmul(s.zw, vec2f(e.x, -e.y))) * params.y;
  // i kx h, i kz h.
  let sx = vec2f(-k.x * h.y, k.x * h.x);
  let sz = vec2f(-k.y * h.y, k.y * h.x);
  let curvature = -dot(k.xy, k.xy) * h;
  // curvature + i sx: real part the curvature, imaginary sx after the transform (both real).
  data[i] = vec4f(curvature.x - sx.y, curvature.y + sx.x, sz);
}
`;
}

function swellMapSource(ocean: Ocean, rect: SwellMapRect): string {
  return /* wgsl */ `
@group(0) @binding(0) var<uniform> params: vec4f;
@group(0) @binding(1) var map: texture_storage_2d<rgba16float, write>;
${swellWgsl(ocean, "params.zw")}
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (any(gid.xy >= vec2u(${rect.dims[0]}u, ${rect.dims[1]}u))) { return; }
  let xz = vec2f(${f(rect.min[0])}, ${f(rect.min[1])}) + (vec2f(gid.xy) + vec2f(0.5)) * ${f(rect.texel)};
  textureStore(map, vec2i(gid.xy), vec4f(swellHeight(xz, params.x), swellGradient(xz, params.x), 0.0));
}
`;
}

function assembleSource(n: number): string {
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read> data: array<vec4f>;
@group(0) @binding(1) var level0: texture_storage_2d_array<rgba16float, write>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let v = data[(gid.z * ${n}u + gid.y) * ${n}u + gid.x];
  // (curvature, slope x) from the first signal, slope z from the second.
  textureStore(level0, vec2i(gid.xy), i32(gid.z), vec4f(v.x, v.y, v.z, v.y * v.y + v.z * v.z));
}
`;
}

function mipSource(): string {
  return /* wgsl */ `
@group(0) @binding(0) var above: texture_2d_array<f32>;
@group(0) @binding(1) var below: texture_storage_2d_array<rgba16float, write>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let size = textureDimensions(below);
  if (any(gid.xy >= size)) { return; }
  let c = vec2i(gid.xy) * 2;
  let l = i32(gid.z);
  let sum = textureLoad(above, c, l, 0) + textureLoad(above, c + vec2i(1, 0), l, 0) + textureLoad(above, c + vec2i(0, 1), l, 0) + textureLoad(above, c + vec2i(1, 1), l, 0);
  textureStore(below, vec2i(gid.xy), l, sum * 0.25);
}
`;
}

/** WGSL for sampling the detail (needs `oceanDetail: texture_2d_array<f32>` and
 * `oceanSampler`; `origin` as swellWgsl's): `fn oceanDetailAt(xz, along, across) -> vec4f`, the cascades summed,
 * filtered over the pixel's footprint on the surface -- the two axes of the ellipse it
 * covers, in meters (anisotropically: towards the horizon a pixel is a long sliver) --
 * as (curvature, slope x, slope z, slope variance: what the filtering averaged away, per axis). */
export function oceanDetailWgsl(ocean: Ocean | null, origin = "vec2f(0.0)"): string {
  if (!ocean) return `fn oceanDetailAt(xz: vec2f, along: vec2f, across: vec2f) -> vec4f { return vec4f(0.0); }`;
  const terms = ocean.tiles.map((L, c) => {
    return `  {
    let s = textureSampleGrad(oceanDetail, oceanSampler, (xz + ${origin}) / ${f(L)}, ${c}, along / ${f(L)}, across / ${f(L)});
    sum = sum + vec4f(s.xyz, max(s.w - dot(s.yz, s.yz), 0.0) * 0.5);
  }`;
  });
  return /* wgsl */ `
fn oceanDetailAt(xz: vec2f, along: vec2f, across: vec2f) -> vec4f {
  var sum = vec4f(0.0);
${terms.join("\n")}
  return sum;
}`;
}

/** WGSL for the swell through the map (needs `swellMap: texture_2d<f32>` and the linear,
 * edge-clamped `sampler` named): `fn swellAt(xz, t) -> vec3f`, (height, gradient) without the
 * ramp, sampled from the map round the tank and summed beyond it. */
export function swellMapWgsl(ocean: Ocean | null, rect: SwellMapRect | null, sampler: string): string {
  if (!ocean || !rect) return `fn swellAt(xz: vec2f, t: f32) -> vec3f { return vec3f(0.0); }`;
  return /* wgsl */ `
fn swellAt(xz: vec2f, t: f32) -> vec3f {
  let uv = (xz - vec2f(${f(rect.min[0])}, ${f(rect.min[1])})) / vec2f(${f(rect.dims[0] * rect.texel)}, ${f(rect.dims[1] * rect.texel)});
  if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) { return vec3f(swellHeight(xz, t), swellGradient(xz, t)); }
  let map = textureSampleLevel(swellMap, ${sampler}, uv, 0.0).xyz;
  // Handing over to the sum across the map's last metres, not at its edge: the map's bilinear
  // heights differ from the sum's by a few millimetres at a choppy sea's sharp crests -- a step
  // that caught the sky as a bright line.
  let edge = min(min(uv.x, 1.0 - uv.x) * ${f(rect.dims[0] * rect.texel)}, min(uv.y, 1.0 - uv.y) * ${f(rect.dims[1] * rect.texel)});
  if (edge >= ${f(MAP_HANDOVER)}) { return map; }
  return mix(vec3f(swellHeight(xz, t), swellGradient(xz, t)), map, smoothstep(0.0, ${f(MAP_HANDOVER)}, edge));
}`;
}
