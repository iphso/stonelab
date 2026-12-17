import { createStorageBuffer, createUniformBuffer, type BoundKernel, type PipelineCache } from "webgpu-compute-kit";
import { swellWgsl, type Ocean } from "./ocean.js";
import { seaInwardWgsl } from "./sea.js";

/**
 * Wakes: what has happened to the open sea -- the waves the simulated water sends out, a
 * stone's rings, a boat's wake -- carried out across it, as far as they go.
 *
 * The open sea itself (ocean.ts) is a pure function of place and time: it has no history,
 * so it can be drawn anywhere at no cost, but nothing done to it can last. The tank (the
 * FLIP simulation) has history, but only a few metres of it. This is the part in between:
 * the sea's departure from its spectrum, simulated -- linear water waves, which is what any
 * disturbance becomes a little way from where it was made -- on a stack of nested grids round
 * the tank (a clipmap: Losasso & Hoppe 2004, for terrain), each twice as coarse and twice as
 * wide as the one inside it. WAKE_LEVELS of WAKE_N^2 cells, from the tank's own cell size out
 * to kilometres, at a fixed cost: a wave goes on outwards from level to level, carried on each
 * by as many cells as it needs, and what is too short for a level dies at its edge -- as it
 * would long before it got that far, on screen, being smaller than a pixel there.
 *
 * The waves: deep-water linear (Airy) waves, as a surface height eta and the velocity
 * potential phi at the surface,
 *
 *   d phi / dt = -g eta - p / rho,      d eta / dt = K phi,
 *
 * where K, the vertical derivative of a potential decaying downwards, multiplies each
 * Fourier component by its wavenumber |k| (so w^2 = g |k|: the waves keep their dispersion,
 * which is what gives a wake its shape -- Kelvin's 19.5 degrees -- and a stone its spreading
 * rings). K is not local; on a grid it is a convolution (Tessendorf 2004, "Interactive Water
 * Surfaces", iWave), but its kernel falls off only as 1 / r^3, so cut off at a few cells
 * it gets long waves wrong. Here it is split across the levels: each carries |k| over the
 * octave or two of wavenumbers it resolves well, with a kernel that is smooth in wavenumber
 * -- so short in space (KERNEL_RADIUS cells) --, and the longer waves' share comes up from
 * the coarser levels:
 *
 *   K phi on level l = high_l phi_l + up(low_{l+1}),   low_l = band_l phi_l + up(low_{l+1}),
 *
 * where high is |k| (1 - S(2k / kappa)), band |k| (S(k / kappa) - S(2k / kappa)), and on the
 * coarsest level low is |k| S(k / kappa): the sums telescope to |k| on every level.
 *
 * Between levels:
 * - Up: each coarse cell under the fine level's trustworthy middle takes the fine level's
 *   values, filtered (restrict).
 * - Down: the fine level's edge takes the coarse level's values, wholly over its outer RING
 *   cells (the reach of the kernel), and as a sponge out to SPONGE cells -- which absorbs what
 *   the coarse level can't carry, and lets in what it can (sponge).
 *
 * The levels are centred on the tank, and move with it by whole cells of their own: storage
 * is toroidal (a cell at world index i lives at i mod WAKE_N), so moving costs nothing but
 * the strip of cells coming in, which are filled from the level outside (init).
 *
 * The tank and the wakes: in the tank's middle, away from its relaxation zone (sea.ts), the
 * simulated water's height sets the wakes' (force) -- its own departure from the swell --,
 * and from there they carry it on, out through the relaxation zone that would otherwise have
 * damped it, and beyond. The renderer draws the open sea's surface as the swell plus the
 * wakes (wakeWgsl), so a wave leaving the simulated water goes on across the sea.
 */

export const WAKE_N = 256;
export const WAKE_LEVELS = 11;
/** The kernels' reach (cells). */
export const KERNEL_RADIUS = 8;
/** A fine level's outer cells taken wholly from the coarse level (at least the kernel's reach). */
const RING = KERNEL_RADIUS + 1;
/** ... and out to here, a sponge towards it. */
export const SPONGE = 24;
/** The renderer blends from a level to the next coarser one over this many cells inside the sponge. */
const RENDER_BLEND = 16;
/** The split between levels (rad per cell): a level's own band ends here. */
const KAPPA = 0.55 * Math.PI;
/** The longest step (s): a level-0 wave at the grid's Nyquist turns by under one radian. */
const DT_MAX = 1 / 40;
/** The waves' decay (1/s): very little -- wakes are meant to carry. */
const DAMPING = 0.015;
/** Stones per frame. */
const MAX_IMPULSES = 8;
/** How far in from the tank's relaxation zone the simulated water's height takes over the wakes'
 * fully (m). */
const FORCE_RAMP = 0.4;

const WG = 16;

const smoothstep = (a: number, b: number, x: number) => {
  const t = Math.min(Math.max((x - a) / (b - a), 0), 1);
  return t * t * (3 - 2 * t);
};
const lowpass = (x: number) => 1 - smoothstep(0.2, 1, x);

export type KernelKind = "high" | "band" | "low";

/** A kernel's target spectrum at wavenumber k (rad per cell), as split (see the file comment). */
export function kernelTarget(kind: KernelKind, k: number): number {
  switch (kind) {
    case "high":
      return k * (1 - lowpass((2 * k) / KAPPA));
    case "band":
      return k * (lowpass(k / KAPPA) - lowpass((2 * k) / KAPPA));
    case "low":
      return k * lowpass(k / KAPPA);
  }
}

/** Taps (row-major, (2R + 1)^2, R = KERNEL_RADIUS), radially symmetric, fitted by least
 * squares -- their spectrum, or what `realize` makes of it (linear in it) -- to `target` over the grid's wavenumbers (rad per cell; outside the circle |k| = pi,
 * where the grid's corners hold wavenumbers no direction has, loosely), with their sum -- the
 * response to a level surface -- held at zero; `flat`: their second moment too, so the
 * response rises from zero as k^4, not k^2 (summed over the levels, k^2 added up to a
 * stiffness the long waves felt). */
function fitTaps(target: (kx: number, kz: number) => number, flat: boolean, realize?: (column: (kx: number, kz: number) => number, kx: number, kz: number) => number): Float64Array {
  const R = KERNEL_RADIUS;
  // Symmetry classes: (i, j), 0 <= j <= i, within the radius; each with its orbit.
  const classes: [number, number][][] = [];
  for (let i = 0; i <= R; i++)
    for (let j = 0; j <= i; j++) {
      if (i * i + j * j > (R + 0.5) ** 2) continue;
      const orbit = new Set<string>();
      for (const [a, b] of [[i, j], [j, i]] as [number, number][])
        for (const sa of [1, -1]) for (const sb of [1, -1]) orbit.add(`${sa * a},${sb * b}`);
      classes.push([...orbit].map((o) => o.split(",").map(Number) as [number, number]));
    }
  const n = classes.length;
  const column = (orbit: [number, number][]) => (kx: number, kz: number) => orbit.reduce((sum, [a, b]) => sum + Math.cos(kx * a + kz * b), 0);
  const basis = (kx: number, kz: number) => classes.map((orbit) => (realize ? realize(column(orbit), kx, kz) : column(orbit)(kx, kz)));
  const ata = Array.from({ length: n }, () => new Float64Array(n));
  const atb = new Float64Array(n);
  const G = 48;
  for (let r = 0; r <= G; r++)
    for (let c = 0; c <= G; c++) {
      const kx = (Math.PI * c) / G;
      const kz = (Math.PI * r) / G;
      const k = Math.hypot(kx, kz);
      const w = r === 0 && c === 0 ? 1e4 : k <= Math.PI ? 1 : 0.05;
      const t = target(kx, kz);
      const phi = basis(kx, kz);
      for (let a = 0; a < n; a++) {
        atb[a]! += w * phi[a]! * t;
        for (let b = 0; b < n; b++) ata[a]![b]! += w * phi[a]! * phi[b]!;
      }
    }
  if (flat) {
    const moment = classes.map((orbit) => orbit.reduce((sum, [a]) => sum + a * a, 0));
    for (let a = 0; a < n; a++) for (let b = 0; b < n; b++) ata[a]![b]! += 1e4 * moment[a]! * moment[b]!;
  }
  // Gaussian elimination with partial pivoting.
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let r = col + 1; r < n; r++) if (Math.abs(ata[r]![col]!) > Math.abs(ata[pivot]![col]!)) pivot = r;
    [ata[col], ata[pivot]] = [ata[pivot]!, ata[col]!];
    [atb[col], atb[pivot]] = [atb[pivot]!, atb[col]!];
    for (let r = col + 1; r < n; r++) {
      const m = ata[r]![col]! / ata[col]![col]!;
      for (let c = col; c < n; c++) ata[r]![c]! -= m * ata[col]![c]!;
      atb[r]! -= m * atb[col]!;
    }
  }
  const x = new Float64Array(n);
  for (let r = n - 1; r >= 0; r--) {
    let sum = atb[r]!;
    for (let c = r + 1; c < n; c++) sum -= ata[r]![c]! * x[c]!;
    x[r] = sum / ata[r]![r]!;
  }
  const S = 2 * R + 1;
  const taps = new Float64Array(S * S);
  classes.forEach((orbit, i) => {
    for (const [a, b] of orbit) taps[(b + R) * S + (a + R)] = x[i]!;
  });
  // The sum exactly zero: a level sea stays level.
  const sum = taps.reduce((acc, v) => acc + v, 0);
  taps[R * S + R]! -= sum;
  return taps;
}

/** A kernel's actual spectrum at (kx, kz) (rad per cell). */
export function kernelSpectrum(taps: Float64Array, kx: number, kz: number): number {
  const R = KERNEL_RADIUS;
  const S = 2 * R + 1;
  let sum = 0;
  for (let b = -R; b <= R; b++) for (let a = -R; a <= R; a++) sum += taps[(b + R) * S + (a + R)]! * Math.cos(kx * a + kz * b);
  return sum;
}

/** Catmull-Rom weights at t in [0, 1] between the middle two of four samples. */
function catmullRom(t: number): [number, number, number, number] {
  const t2 = t * t;
  const t3 = t2 * t;
  return [(-t3 + 2 * t2 - t) / 2, (3 * t3 - 5 * t2 + 2) / 2, (-3 * t3 + 4 * t2 + t) / 2, (t3 - t2) / 2];
}
/** What interpolation from the next level out (Catmull-Rom, at a quarter of the way between its
 * cells, as a fine level's cells all lie) passes of a wave at (kx, kz) there (rad per coarse
 * cell). (Bilinear passed 0.92 of a wave in the middle of a level's band, and the loss
 * compounded level by level: long waves felt K a seventh short.) */
export function upTransfer(kx: number, kz: number): number {
  const w = catmullRom(0.25);
  const axis = (k: number) => {
    let re = 0;
    let im = 0;
    w.forEach((wj, j) => {
      re += wj * Math.cos(k * (j - 1.25));
      im += wj * Math.sin(k * (j - 1.25));
    });
    return Math.hypot(re, im);
  };
  return axis(kx) * axis(kz);
}
/** What the restriction to the next level out passes of a wave at (kx, kz) (rad per fine cell):
 * [-1 9 9 -1] / 16 each way (restrictSource). */
export function downTransfer(kx: number, kz: number): number {
  const r = (k: number) => (9 * Math.cos(k / 2) - Math.cos((3 * k) / 2)) / 8;
  return r(kx) * r(kz);
}

/** The share of K a level gets from the levels outside it, at (kx, kz) (rad per its cell), per
 * its cell, given their band and low kernels, `depth` levels of them: each level out sees the
 * wave restricted from the one inside it, and its share comes back in interpolated. Nothing
 * comes up of what a coarser level can't hold. */
export function coarseShare(band: Float64Array, low: Float64Array, kx: number, kz: number, depth = WAKE_LEVELS - 1): number {
  const lowOf = (m: number, x: number, z: number): number => {
    if (Math.hypot(x, z) > 0.95 * Math.PI) return 0;
    if (m === depth) return kernelSpectrum(low, x, z);
    return kernelSpectrum(band, x, z) + 0.5 * upTransfer(2 * x, 2 * z) * downTransfer(x, z) * lowOf(m + 1, 2 * x, 2 * z);
  };
  return 0.5 * upTransfer(2 * kx, 2 * kz) * downTransfer(kx, kz) * lowOf(1, 2 * kx, 2 * kz);
}

export interface WakeKernels {
  /** Every level's own share of K. */
  high: Float64Array;
  /** What a level passes inwards (with the levels outside it). */
  band: Float64Array;
  /** The coarsest level's: what it passes inwards, and its own share of K for its own waves. */
  low: Float64Array;
  root: Float64Array;
}

let kernels: WakeKernels | null = null;

/** The kernels (see the file comment). band and low are fitted to their split of |k|; high to
 * |k| less what actually comes up from outside -- the coarser levels' kernels as fitted, through
 * the interpolation -- so a level's K is |k| as nearly as its own kernel can make it; and root,
 * the coarsest level's, to |k| less its high. */
export function wakeKernels(): WakeKernels {
  if (kernels) return kernels;
  const kOf = (kx: number, kz: number) => Math.min(Math.hypot(kx, kz), Math.PI);
  const low = fitTaps((kx, kz) => kernelTarget("low", kOf(kx, kz)), false);
  // band: what makes a level's low -- its band, plus what comes up to it from outside, each level
  // out seeing the wave restricted and its share interpolated back in -- |k| S(k / kappa) as
  // realized. Linear in the band's taps (the levels out all have the same), so a least-squares
  // fit of the realized sum directly.
  const band = fitTaps((kx, kz) => kernelTarget("low", kOf(kx, kz)), true, (spectrum, kx, kz) => {
    // (Its own spectrum everywhere -- the grid's corners too, or the fit leaves them free --, and
    // the levels out's where they can hold the wave.)
    let sum = spectrum(kx, kz);
    let gain = 0.5 * upTransfer(2 * kx, 2 * kz) * downTransfer(kx, kz);
    for (let j = 1; j < WAKE_LEVELS - 1 && Math.hypot(2 * kx, 2 * kz) <= 0.95 * Math.PI; j++) {
      kx *= 2;
      kz *= 2;
      sum += gain * spectrum(kx, kz);
      gain *= 0.5 * upTransfer(2 * kx, 2 * kz) * downTransfer(kx, kz);
    }
    return sum;
  });
  const high = fitTaps((kx, kz) => Math.min(Math.hypot(kx, kz), Math.PI) - coarseShare(band, low, kx, kz), true);
  const root = fitTaps((kx, kz) => Math.min(Math.hypot(kx, kz), Math.PI) - kernelSpectrum(high, kx, kz), false);
  kernels = { high, band, low, root };
  return kernels;
}

/** A float literal for WGSL. */
const f = (v: number) => {
  const s = `${+v.toPrecision(8)}`;
  return /[.e]/.test(s) ? s : `${s}.0`;
};

/** The wakes' uniforms: per level (a: storage offset x, z, and the offset from twice the next
 * level's corner -- where its cells lie in the next one's; s: the move since the last frame,
 * in its own cells; b: its lower corner in the tank's coordinates, cell size, 1 / cell size),
 * then the step, the boat, the tank, and the sea. */
const LEVEL_BYTES = 48;
const WAKE_BYTES = WAKE_LEVELS * LEVEL_BYTES + 5 * 16;

const COMMON = /* wgsl */ `
const N: u32 = ${WAKE_N}u;
const MASK: u32 = ${WAKE_N - 1}u;
const LEVELS: u32 = ${WAKE_LEVELS}u;
struct Level { a: vec4i, s: vec4i, b: vec4f };
struct Wake {
  levels: array<Level, ${WAKE_LEVELS}>,
  // dt, gravity, damping, time
  step: vec4f,
  // x, z (the tank's coordinates), heading (rad from +x towards +z), pressure / density (m^2/s^2)
  boat: vec4f,
  // length, beam (m), how much the tank sees of the wakes (0..1), 0
  boatSize: vec4f,
  // the tank's size in x and z, its relaxation zone (m), and how far its water sets the wakes' (0..1)
  tank: vec4f,
  // the tank's place in the sea (wrapped), the still level, the swell's growth (0..1)
  sea: vec4f,
};
@group(0) @binding(0) var<uniform> wake: Wake;

// Cell c (the level's own, from its lower corner) of level l, in the buffers.
fn slot(l: u32, c: vec2i) -> u32 {
  let o = wake.levels[l].a.xy;
  return l * N * N + (u32(c.x + o.x) & MASK) + N * (u32(c.y + o.y) & MASK);
}
// Cell c of level l's centre, in the tank's coordinates.
fn cellCentre(l: u32, c: vec2i) -> vec2f {
  let b = wake.levels[l].b;
  return b.xy + (vec2f(c) + vec2f(0.5)) * b.z;
}
// How far cell c lies in from its level's edge (cells).
fn inFromEdge(c: vec2i) -> i32 {
  return min(min(c.x, c.y), min(i32(N) - 1 - c.x, i32(N) - 1 - c.y));
}
// Where cell c of level l lies in level l + 1, in its cells (a cell's value at its integer index).
fn coarseCoord(l: u32, c: vec2i) -> vec2f {
  return (vec2f(c + wake.levels[l].a.zw) + vec2f(0.5)) * 0.5 - vec2f(0.5);
}
`;

/** Interpolation from the next coarser level (Catmull-Rom, 4 x 4: see upTransfer), of a
 * buffer `name` of `type`. */
const interp = (name: string, type: string) => /* wgsl */ `
fn up_${name}(l: u32, c: vec2i) -> ${type} {
  let x = coarseCoord(l, c);
  let i = vec2i(floor(x)) - vec2i(1);
  let t = x - floor(x);
  let t2 = t * t;
  let t3 = t2 * t;
  let wx = array<f32, 4>(0.5 * (-t3.x + 2.0 * t2.x - t.x), 0.5 * (3.0 * t3.x - 5.0 * t2.x + 2.0), 0.5 * (-3.0 * t3.x + 4.0 * t2.x + t.x), 0.5 * (t3.x - t2.x));
  let wz = array<f32, 4>(0.5 * (-t3.y + 2.0 * t2.y - t.y), 0.5 * (3.0 * t3.y - 5.0 * t2.y + 2.0), 0.5 * (-3.0 * t3.y + 4.0 * t2.y + t.y), 0.5 * (t3.y - t2.y));
  var sum = ${type}(0.0);
  for (var b = 0; b < 4; b = b + 1) {
    var row = ${type}(0.0);
    for (var a = 0; a < 4; a = a + 1) { row = row + wx[a] * ${name}[slot(l + 1u, i + vec2i(a, b))]; }
    sum = sum + wz[b] * row;
  }
  return sum;
}`;

const HEAD_2D = /* wgsl */ `@compute @workgroup_size(${WG}, ${WG}, 1)`;

/** A per-level pass: `level` from a uniform. */
const LEVEL_SEL = /* wgsl */ `@group(0) @binding(1) var<uniform> sel: vec4u;`;

/** WGSL (needs `field`, `seaEdge` and the swell): `fn waterHeight(p) -> f32`, the simulated
 * water's height over level 0's cell centred at p (the tank's coordinates; -1 outside the
 * tank), and `fn seaHeight(p) -> f32`, the open sea's surface there without the wakes. */
const HEIGHTS = /* wgsl */ `
// The columns of the render field under the cell, each the integral of
// smoothstep(0.25, 0.75, density) up from the floor (render-shaders.ts seaEdgeSource: it
// lands at the iso level for a smooth surface, and a drop of spray above adds only its own
// small volume).
fn waterHeight(p: vec2f) -> f32 {
  let dims = vec3i(textureDimensions(field));
  let voxel = wake.tank.x / f32(dims.x);
  let h = wake.levels[0].b.z;
  let lo = vec2i(floor((p - vec2f(0.5 * h)) / voxel));
  let hi = vec2i(ceil((p + vec2f(0.5 * h)) / voxel)) - vec2i(1);
  var sum = 0.0;
  var count = 0.0;
  for (var z = lo.y; z <= hi.y; z = z + 1) {
    for (var x = lo.x; x <= hi.x; x = x + 1) {
      if (x < 0 || z < 0 || x >= dims.x || z >= dims.z) { continue; }
      var column = 0.0;
      for (var y = 0; y < dims.y; y = y + 1) {
        column = column + smoothstep(0.25, 0.75, textureLoad(field, vec3i(x, y, z), 0).r);
      }
      sum = sum + column * voxel;
      count = count + 1.0;
    }
  }
  if (count < 1.0) { return -1.0; }
  return sum / count;
}
// (render-shaders.ts seaHeight: the swell, raised to meet the simulated water's mean level.)
fn seaHeight(p: vec2f) -> f32 { return wake.sea.z + wake.sea.w * swellHeight(p, wake.step.w) + seaEdge[0]; }`;

/** The simulated water's height in the tank's middle sets the wakes' (level 0). */
function forceSource(ocean: Ocean | null, seaSides: number): string {
  return /* wgsl */ `
${COMMON}
@group(0) @binding(1) var<storage, read_write> state: array<vec2f>;
@group(0) @binding(2) var field: texture_3d<f32>;
@group(0) @binding(3) var<storage, read> seaEdge: array<f32>;
${swellWgsl(ocean, "wake.sea.xy")}
${seaInwardWgsl(seaSides, "wake.tank.xy")}
${HEIGHTS}
${HEAD_2D}
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec2i(gid.xy);
  if (any(gid.xy >= vec2u(N)) || wake.tank.w <= 0.0) { return; }
  let p = cellCentre(0u, c);
  let inward = seaInward(p);
  if (inward <= wake.tank.z) { return; }
  let w = smoothstep(wake.tank.z, wake.tank.z + ${f(FORCE_RAMP)}, inward) * wake.tank.w;
  let water = waterHeight(p);
  if (water < 0.0) { return; }
  // Its departure from the open sea's surface there.
  let i = slot(0u, c);
  var s = state[i];
  s.x = mix(s.x, water - seaHeight(p), w);
  state[i] = s;
}
`;
}

/** Up: level sel.x's cells under level sel.x - 1's trustworthy middle take its values,
 * filtered ([-1 9 9 -1] / 16 each way: sharper than a box, which took a sixth off waves four
 * coarse cells long at every level). */
function restrictSource(): string {
  return /* wgsl */ `
${COMMON}
${LEVEL_SEL}
@group(0) @binding(2) var<storage, read_write> state: array<vec2f>;
${HEAD_2D}
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (any(gid.xy >= vec2u(N))) { return; }
  let l = sel.x;
  let fine = l - 1u;
  let c = vec2i(gid.xy);
  let i0 = 2 * c - wake.levels[fine].a.zw;
  let lo = ${SPONGE};
  let hi = i32(N) - 1 - ${SPONGE};
  if (any(i0 - vec2i(1) < vec2i(lo)) || any(i0 + vec2i(2) > vec2i(hi))) { return; }
  var w = array<f32, 4>(-0.0625, 0.5625, 0.5625, -0.0625);
  var sum = vec2f(0.0);
  for (var b = 0; b < 4; b = b + 1) {
    for (var a = 0; a < 4; a = a + 1) {
      sum = sum + w[a] * w[b] * state[slot(fine, i0 + vec2i(a - 1, b - 1))];
    }
  }
  state[slot(l, c)] = sum;
}
`;
}

/** phi on every level: d phi / dt = -g eta - p / rho (the boat: a patch of pressure, a
 * Gaussian along and across its heading, widened to the cell so a coarse level still holds
 * all of it), and the slight damping. */
function phiSource(): string {
  return /* wgsl */ `
${COMMON}
@group(0) @binding(1) var<storage, read_write> state: array<vec2f>;
${HEAD_2D}
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (any(gid.xy >= vec2u(N))) { return; }
  let l = gid.z;
  let c = vec2i(gid.xy);
  let i = slot(l, c);
  var s = state[i];
  let dt = wake.step.x;
  var pressure = 0.0;
  if (wake.boat.w != 0.0) {
    let h = wake.levels[l].b.z;
    let d = cellCentre(l, c) - wake.boat.xy;
    let dir = vec2f(cos(wake.boat.z), sin(wake.boat.z));
    let q = vec2f(dot(d, dir), dot(d, vec2f(-dir.y, dir.x)));
    let sigma = 0.25 * wake.boatSize.xy;
    let wide = sqrt(sigma * sigma + vec2f(0.25 * h * h));
    let e = q / wide;
    pressure = wake.boat.w * (sigma.x * sigma.y) / (wide.x * wide.y) * exp(-0.5 * dot(e, e));
  }
  s.y = s.y - dt * (wake.step.y * s.x + pressure);
  state[i] = s * (1.0 - wake.step.z * dt);
}
`;
}

/** Generated straight-line taps: for each kernel, `acc_<name> += w * tile[...]`. */
function tapsWgsl(kernels: { name: string; taps: Float64Array }[]): string {
  const R = KERNEL_RADIUS;
  const S = 2 * R + 1;
  const T = WG + 2 * R;
  const lines: string[] = [];
  for (let b = -R; b <= R; b++)
    for (let a = -R; a <= R; a++) {
      const terms = kernels.map((k) => ({ name: k.name, w: k.taps[(b + R) * S + (a + R)]! })).filter((t) => t.w !== 0);
      if (terms.length === 0) continue;
      lines.push(`  { let v = tile[base + ${b * T + a}]; ${terms.map((t) => `acc_${t.name} = acc_${t.name} + ${f(t.w)} * v;`).join(" ")} }`);
    }
  return lines.join("\n");
}

/** K's two parts on every level, from phi: (high, band) -- or on the coarsest (all of K, low)
 * (see wakeKernels), per meter. phi is read into workgroup memory with the kernel's
 * reach round it. */
function kernelSource(): string {
  const R = KERNEL_RADIUS;
  const T = WG + 2 * R;
  const { high, band, low, root } = wakeKernels();
  return /* wgsl */ `
${COMMON}
@group(0) @binding(1) var<storage, read> state: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> parts: array<vec2f>;
var<workgroup> tile: array<f32, ${T * T}>;
${HEAD_2D}
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let l = gid.z;
  let origin = vec2i(wg.xy) * ${WG} - vec2i(${R});
  for (var k = li; k < ${T * T}u; k = k + ${WG * WG}u) {
    let c = origin + vec2i(i32(k % ${T}u), i32(k / ${T}u));
    tile[k] = state[slot(l, c)].y;
  }
  workgroupBarrier();
  let base = i32((lid.y + ${R}u) * ${T}u + lid.x + ${R}u);
  var acc_high = 0.0;
  var acc_band = 0.0;
  var acc_low = 0.0;
  var acc_root = 0.0;
${tapsWgsl([
  { name: "high", taps: high },
  { name: "band", taps: band },
  { name: "low", taps: low },
  { name: "root", taps: root },
])}
  let inv = wake.levels[l].b.w;
  let coarsest = l == LEVELS - 1u;
  parts[slot(l, vec2i(gid.xy))] = select(vec2f(acc_high, acc_band), vec2f(acc_high + acc_root, acc_low), coarsest) * inv;
}
`;
}

/** low on level sel.x: its band plus the coarser levels' low (coarsest: its own low). */
function cascadeSource(): string {
  return /* wgsl */ `
${COMMON}
${LEVEL_SEL}
@group(0) @binding(2) var<storage, read> parts: array<vec2f>;
@group(0) @binding(3) var<storage, read_write> low: array<f32>;
${interp("low", "f32")}
${HEAD_2D}
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (any(gid.xy >= vec2u(N))) { return; }
  let l = sel.x;
  let c = vec2i(gid.xy);
  var v = parts[slot(l, c)].y;
  if (l < LEVELS - 1u) { v = v + up_low(l, c); }
  low[slot(l, c)] = v;
}
`;
}

/** eta on every level: d eta / dt = K phi = high + the coarser levels' low. */
function etaSource(): string {
  return /* wgsl */ `
${COMMON}
@group(0) @binding(1) var<storage, read_write> state: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> parts: array<vec2f>;
@group(0) @binding(3) var<storage, read> low: array<f32>;
${interp("low", "f32")}
${HEAD_2D}
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (any(gid.xy >= vec2u(N))) { return; }
  let l = gid.z;
  let c = vec2i(gid.xy);
  let i = slot(l, c);
  var k = parts[i].x;
  if (l < LEVELS - 1u) { k = k + up_low(l, c); }
  var s = state[i];
  s.x = s.x + wake.step.x * k;
  state[i] = s;
  // (Kept: the rate of rise, for the tank's view of the wakes -- departureSource.)
  parts[i].x = k;
}
`;
}

/** The tank's view of the wakes (sea.ts createSeaDeparture): over its footprint -- level 0's
 * cells, which are the tank's own --, (eta, the surface velocity grad phi, the rate of rise
 * K phi), all scaled by how much it sees of them (0..1). */
function departureSource(): string {
  return /* wgsl */ `
${COMMON}
@group(0) @binding(1) var<storage, read> state: array<vec2f>;
@group(0) @binding(2) var<storage, read> parts: array<vec2f>;
@group(0) @binding(3) var departure: texture_storage_2d<rgba32float, write>;
${HEAD_2D}
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let dims = textureDimensions(departure);
  if (any(gid.xy >= dims)) { return; }
  let b = wake.levels[0].b;
  // The tank's cell (i, j) is level 0's cell (i, j) less its corner, in cells.
  let c = vec2i(gid.xy) + vec2i(round(-b.xy * b.w));
  let i = slot(0u, c);
  let inv = 0.5 * b.w;
  let u = (state[slot(0u, c + vec2i(1, 0))].y - state[slot(0u, c - vec2i(1, 0))].y) * inv;
  let w = (state[slot(0u, c + vec2i(0, 1))].y - state[slot(0u, c - vec2i(0, 1))].y) * inv;
  textureStore(departure, vec2i(gid.xy), wake.boatSize.z * vec4f(state[i].x, u, w, parts[i].x));
}
`;
}

/** Down: level sel.x's edge towards the next coarser level's values (the coarsest's towards a
 * calm sea): wholly over RING cells, then a sponge out to SPONGE. `init`: instead, the cells
 * that have just come in as the level moved take the coarser level's values. */
function edgeSource(init: boolean): string {
  return /* wgsl */ `
${COMMON}
${LEVEL_SEL}
@group(0) @binding(2) var<storage, read_write> state: array<vec2f>;
${interp("state", "vec2f")}
${HEAD_2D}
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (any(gid.xy >= vec2u(N))) { return; }
  let l = sel.x;
  let c = vec2i(gid.xy);
  ${
    init
      ? `let old = c + wake.levels[l].s.xy;
  if (all(old >= vec2i(0)) && all(old < vec2i(i32(N)))) { return; }
  let weight = 1.0;`
      : `let e = inFromEdge(c);
  if (e >= ${SPONGE}) { return; }
  let ramp = 1.0 - smoothstep(${RING}.0, ${SPONGE}.0, f32(e));
  let weight = select(ramp * ramp, 1.0, e < ${RING});`
  }
  var goal = vec2f(0.0);
  if (l < LEVELS - 1u) { goal = up_state(l, c); }
  let i = slot(l, c);
  state[i] = mix(state[i], goal, weight);
}
`;
}

/** Stones: each a ring-shaped dip (a Laplacian of a Gaussian: no net water added), on every
 * level, widened to the cell. */
function impulseSource(): string {
  return /* wgsl */ `
${COMMON}
@group(0) @binding(1) var<uniform> stones: array<vec4f, ${MAX_IMPULSES + 1}>;
@group(0) @binding(2) var<storage, read_write> state: array<vec2f>;
${HEAD_2D}
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (any(gid.xy >= vec2u(N))) { return; }
  let l = gid.z;
  let c = vec2i(gid.xy);
  let h = wake.levels[l].b.z;
  let p = cellCentre(l, c);
  var add = 0.0;
  let count = u32(stones[0].x);
  for (var k = 0u; k < count; k = k + 1u) {
    let s = stones[k + 1u];
    let r2 = s.z * s.z + 0.25 * h * h;
    let d = p - s.xy;
    let q = dot(d, d) / r2;
    add = add - s.w * (s.z * s.z / r2) * (1.0 - q) * exp(-q);
  }
  let i = slot(l, c);
  var v = state[i];
  v.x = v.x + add;
  state[i] = v;
}
`;
}

/** The renderer's copy, every level: (eta, d eta / dx, d eta / dz, 0) at each cell's storage
 * place, for repeat-addressed bilinear sampling (wakeWgsl). */
function publishSource(): string {
  return /* wgsl */ `
${COMMON}
@group(0) @binding(1) var<storage, read> state: array<vec2f>;
@group(0) @binding(2) var published: texture_storage_2d_array<rgba16float, write>;
${HEAD_2D}
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (any(gid.xy >= vec2u(N))) { return; }
  let l = gid.z;
  let c = vec2i(gid.xy);
  let i = slot(l, c);
  let inv = 0.5 * wake.levels[l].b.w;
  let gx = (state[slot(l, c + vec2i(1, 0))].x - state[slot(l, c - vec2i(1, 0))].x) * inv;
  let gz = (state[slot(l, c + vec2i(0, 1))].x - state[slot(l, c - vec2i(0, 1))].x) * inv;
  let o = wake.levels[l].a.xy;
  let at = vec2u(u32(c.x + o.x) & MASK, u32(c.y + o.y) & MASK);
  textureStore(published, at, l, vec4f(state[i].x, gx, gz, 0.0));
}
`;
}

/** The renderer's view of the wakes: per level (lower corner in the tank's coordinates, cell
 * size, 0) and (storage offset, 0, 0); then the boat (x, z, heading, on) and (length, beam,
 * draft, 0). */
export const WAKE_VIEW_VEC4S = 2 * WAKE_LEVELS + 2;

/**
 * WGSL for drawing the wakes (needs `wakeTex: texture_2d_array<f32>`, `wakeSampler` (linear,
 * repeat) and `wakeView: array<vec4f, WAKE_VIEW_VEC4S>`): `fn wakeAt(xz, footprint) -> vec3f`,
 * (height, gradient) at xz (the tank's coordinates), from the finest level holding it whose
 * cells are no smaller than half the footprint (m) -- so far off a pixel sees the wakes
 * filtered to its size --, blended into the next level out across its sponge; and the boat:
 * `fn boatHit(ro, rd) -> f32` (-1 for a miss) and `fn boatNormal(p) -> vec3f`.
 */
export function wakeWgsl(): string {
  return /* wgsl */ `
const WAKE_LEVELS: u32 = ${WAKE_LEVELS}u;
const WAKE_N: f32 = ${WAKE_N}.0;
// Level l's sample at xz: (height, gradient), and how far in from its edge xz lies (cells).
fn wakeSample(xz: vec2f, l: u32) -> vec4f {
  let a = wakeView[2u * l];
  let u = (xz - a.xy) / a.z;
  let e = min(min(u.x, u.y), min(WAKE_N - u.x, WAKE_N - u.y));
  if (e <= ${SPONGE}.0) { return vec4f(0.0, 0.0, 0.0, e); }
  let uv = (u + wakeView[2u * l + 1u].xy) / WAKE_N;
  return vec4f(textureSampleLevel(wakeTex, wakeSampler, uv, i32(l), 0.0).xyz, e);
}
fn wakeAt(xz: vec2f, footprint: f32) -> vec3f {
  let h0 = wakeView[0].z;
  let first = u32(clamp(ceil(log2(max(footprint, 1e-6) / (2.0 * h0))), 0.0, f32(WAKE_LEVELS - 1u)));
  for (var l = first; l < WAKE_LEVELS; l = l + 1u) {
    let s = wakeSample(xz, l);
    if (s.w <= ${SPONGE}.0) { continue; }
    let w = smoothstep(${SPONGE}.0, ${SPONGE + RENDER_BLEND}.0, s.w);
    if (w >= 1.0) { return s.xyz; }
    if (l + 1u == WAKE_LEVELS) { return s.xyz * w; }
    return mix(wakeSample(xz, l + 1u).xyz, s.xyz, w);
  }
  return vec3f(0.0);
}
// The boat: a half-sunk ellipsoid at the wakes' boat, riding the sea's level.
fn boatAxes() -> vec3f { return vec3f(0.5 * wakeView[2u * WAKE_LEVELS + 1u].x, 0.9 * wakeView[2u * WAKE_LEVELS + 1u].z + 0.6, 0.5 * wakeView[2u * WAKE_LEVELS + 1u].y); }
fn boatLocal(p: vec3f) -> vec3f {
  let b = wakeView[2u * WAKE_LEVELS];
  let d = p - vec3f(b.x, view.seaLevel, b.y);
  let dir = vec2f(cos(b.z), sin(b.z));
  return vec3f(dot(d.xz, dir), d.y, dot(d.xz, vec2f(-dir.y, dir.x)));
}
fn boatHit(ro: vec3f, rd: vec3f) -> f32 {
  let b = wakeView[2u * WAKE_LEVELS];
  if (b.w < 0.5) { return -1.0; }
  let axes = boatAxes();
  let o = boatLocal(ro) / axes;
  let dir = vec2f(cos(b.z), sin(b.z));
  let d = vec3f(dot(rd.xz, dir), rd.y, dot(rd.xz, vec2f(-dir.y, dir.x))) / axes;
  let A = dot(d, d);
  let B = dot(o, d);
  let C = dot(o, o) - 1.0;
  let disc = B * B - A * C;
  if (disc < 0.0) { return -1.0; }
  let t = (-B - sqrt(disc)) / A;
  if (t <= 0.0) { return -1.0; }
  // Its deck: cut flat a little above the water.
  let y = ro.y + rd.y * t - view.seaLevel;
  if (y > 0.45 * axes.y) { return -1.0; }
  return t;
}
fn boatNormal(p: vec3f) -> vec3f {
  let b = wakeView[2u * WAKE_LEVELS];
  let axes = boatAxes();
  let q = boatLocal(p) / (axes * axes);
  let dir = vec2f(cos(b.z), sin(b.z));
  let world = vec3f(q.x * dir.x - q.z * dir.y, q.y, q.x * dir.y + q.z * dir.x);
  return normalize(world);
}`;
}

export interface WakeOptions {
  /** The finest level's cell size (m): the tank's. */
  h0: number;
  gravity: number;
  ocean: Ocean | null;
  /** The tank's sea sides (sea.ts seaSides), its size, and its relaxation zone (m). */
  seaSides: number;
  domain: readonly [number, number, number];
  zone: number;
  level: number;
  /** The renderer's density field and the sea's edge offset (render-shaders.ts seaEdgeSource). */
  field: GPUTexture;
  seaEdge: GPUBuffer;
  /** The tank's view of the wakes, written each frame (FlipSolver seaDeparture); null: none. */
  departure: GPUTexture | null;
}

/** A boat circling at `radius` (m) round a fixed point of the sea, at `speed` (m/s). */
export interface Boat {
  centre: [number, number];
  radius: number;
  speed: number;
  length: number;
  beam: number;
  draft: number;
}

/** The wakes on the GPU (see the file comment). */
export class Wakes {
  readonly texture: GPUTexture;
  readonly sampler: GPUSampler;
  /** The renderer's uniforms (WAKE_VIEW_VEC4S vec4s; wakeWgsl). */
  readonly view: GPUBuffer;
  private readonly uniforms: GPUBuffer;
  private readonly stones: GPUBuffer;
  private readonly state: GPUBuffer;
  private readonly parts: GPUBuffer;
  private readonly low: GPUBuffer;
  private readonly selectors: GPUBuffer[] = [];
  private readonly kernels: {
    force: BoundKernel;
    restrict: BoundKernel[];
    phi: BoundKernel;
    parts: BoundKernel;
    cascade: BoundKernel[];
    eta: BoundKernel;
    sponge: BoundKernel[];
    init: BoundKernel[];
    impulse: BoundKernel;
    publish: BoundKernel;
    departure: BoundKernel | null;
  };
  private readonly scratch = new ArrayBuffer(WAKE_BYTES);
  /** Each level's lower corner (world cell index), or null before the first update. */
  private corners: [number, number][] | null = null;
  private lastTime: number | null = null;
  private pending: [number, number, number, number][] = [];
  /** The boat (null: none), and how far round its circle it has gone (rad). */
  boat: Boat | null = null;
  private boatAngle = 0;
  /** Whether the tank's water sets the wakes in its middle. */
  forcing = true;
  /** How much the tank is there (0..1: it fades in and out as it moves to where it is wanted,
   * main.ts): its water sets the wakes' only as far as it is. */
  presence = 1;
  /** Whether the tank sees the wakes (its wave generation relaxes towards them too). */
  feedback = true;
  private shifted = false;
  /** Each level's lower corner in the tank's coordinates, and its storage offset (debugging). */
  private placed: { corner: [number, number]; offset: [number, number] }[] = [];
  private substeps = 0;

  constructor(
    private readonly device: GPUDevice,
    private readonly pipelines: PipelineCache,
    private readonly options: WakeOptions,
  ) {
    const cells = WAKE_LEVELS * WAKE_N * WAKE_N;
    this.state = createStorageBuffer(device, cells * 8, 0, "wake state");
    this.parts = createStorageBuffer(device, cells * 8, 0, "wake K parts");
    this.low = createStorageBuffer(device, cells * 4, 0, "wake low");
    this.uniforms = createUniformBuffer(device, this.scratch, "wake params");
    this.stones = createUniformBuffer(device, new ArrayBuffer((MAX_IMPULSES + 1) * 16), "wake stones");
    this.view = createUniformBuffer(device, new ArrayBuffer(WAKE_VIEW_VEC4S * 16), "wake view");
    this.texture = device.createTexture({
      label: "wakes",
      size: [WAKE_N, WAKE_N, WAKE_LEVELS],
      format: "rgba16float",
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.sampler = device.createSampler({ label: "wakes", addressModeU: "repeat", addressModeV: "repeat", magFilter: "linear", minFilter: "linear" });
    for (let l = 0; l < WAKE_LEVELS; l++) {
      const b = createUniformBuffer(device, new Uint32Array([l, 0, 0, 0]).buffer, `wake level ${l}`);
      this.selectors.push(b);
    }
    const pc = pipelines;
    const u = this.uniforms;
    const perLevel = (name: string, source: string, buffers: GPUBuffer[]) => {
      const pipeline = pc.getPipeline(name, source);
      return this.selectors.map((sel, l) => pc.bind(pipeline, [u, sel, ...buffers], `${name} ${l}`));
    };
    this.kernels = {
      force: pc.bind(pc.getPipeline(`wake force ${options.seaSides}`, forceSource(options.ocean, options.seaSides)), [u, this.state, options.field.createView(), options.seaEdge], "wake force"),
      restrict: perLevel("wake restrict", restrictSource(), [this.state]),
      phi: pc.bind(pc.getPipeline("wake phi", phiSource()), [u, this.state], "wake phi"),
      parts: pc.bind(pc.getPipeline("wake K", kernelSource()), [u, this.state, this.parts], "wake K"),
      cascade: perLevel("wake cascade", cascadeSource(), [this.parts, this.low]),
      eta: pc.bind(pc.getPipeline("wake eta", etaSource()), [u, this.state, this.parts, this.low], "wake eta"),
      sponge: perLevel("wake sponge", edgeSource(false), [this.state]),
      init: perLevel("wake init", edgeSource(true), [this.state]),
      impulse: pc.bind(pc.getPipeline("wake stones", impulseSource()), [u, this.stones, this.state], "wake stones"),
      publish: pc.bind(pc.getPipeline("wake publish", publishSource()), [u, this.state, this.texture.createView({ dimension: "2d-array" })], "wake publish"),
      departure: options.departure
        ? pc.bind(pc.getPipeline("wake departure", departureSource()), [u, this.state, this.parts, options.departure.createView()], "wake departure")
        : null,
    };
  }

  /** The cell size of level l (m). */
  cellSize(l: number): number {
    return this.options.h0 * 2 ** l;
  }

  /** How far the coarsest level reaches from the tank (m). */
  get reach(): number {
    return (this.cellSize(WAKE_LEVELS - 1) * WAKE_N) / 2;
  }

  /** Drops a stone at (x, z) (the tank's coordinates): a dip `depth` deep (m) and `radius` wide. */
  drop(x: number, z: number, radius: number, depth: number): void {
    if (this.pending.length < MAX_IMPULSES) this.pending.push([x, z, radius, depth]);
  }

  /** Writes this frame's uniforms: the levels moved to stay centred on the tank (at `seaOrigin`,
   * its place in the sea, m), the time step from `time` (simulated s), the boat moved on. Before
   * encode. */
  update(time: number, seaOrigin: readonly [number, number], wrappedOrigin: readonly [number, number], ramp: number): void {
    const { h0, domain } = this.options;
    const N = WAKE_N;
    const centre = [seaOrigin[0] + domain[0] / 2, seaOrigin[1] + domain[2] / 2];
    const corners: [number, number][] = [];
    for (let l = 0; l < WAKE_LEVELS; l++) {
      const h = h0 * 2 ** l;
      // Even, so a level's edge lies on the next one's cell boundaries.
      corners.push([2 * Math.floor(centre[0]! / (2 * h)) - N / 2, 2 * Math.floor(centre[1]! / (2 * h)) - N / 2]);
    }
    const old = this.corners;
    this.shifted = old !== null && corners.some((c, l) => c[0] !== old[l]![0] || c[1] !== old[l]![1]);
    this.corners = corners;
    let dt = this.lastTime === null ? 0 : Math.min(Math.max(time - this.lastTime, 0), 0.1);
    this.lastTime = time;
    this.substeps = dt > 0 ? Math.ceil(dt / DT_MAX) : 0;
    if (this.substeps > 0) dt /= this.substeps;

    const i32 = new Int32Array(this.scratch);
    const f32 = new Float32Array(this.scratch);
    const view = new Float32Array(WAKE_VIEW_VEC4S * 4);
    for (let l = 0; l < WAKE_LEVELS; l++) {
      const h = h0 * 2 ** l;
      const [cx, cz] = corners[l]!;
      const next = corners[l + 1];
      const o = (l * LEVEL_BYTES) / 4;
      const mod = (v: number) => ((v % N) + N) % N;
      i32.set([mod(cx), mod(cz), next ? cx - 2 * next[0] : 0, next ? cz - 2 * next[1] : 0], o);
      i32.set(old ? [cx - old[l]![0], cz - old[l]![1], 0, 0] : [0, 0, 0, 0], o + 4);
      const corner = [cx * h - seaOrigin[0], cz * h - seaOrigin[1]];
      f32.set([corner[0]!, corner[1]!, h, 1 / h], o + 8);
      view.set([corner[0]!, corner[1]!, h, 0, mod(cx), mod(cz), 0, 0], l * 8);
      this.placed[l] = { corner: [corner[0]!, corner[1]!], offset: [mod(cx), mod(cz)] };
    }
    const base = (WAKE_LEVELS * LEVEL_BYTES) / 4;
    f32.set([dt, this.options.gravity, DAMPING, time], base);
    const boat = this.boat;
    let boatView = [0, 0, 0, 0, 1, 1, 0, 0];
    if (boat) {
      this.boatAngle += (dt * this.substeps * boat.speed) / boat.radius;
      const a = this.boatAngle;
      const x = boat.centre[0] + boat.radius * Math.cos(a) - seaOrigin[0];
      const z = boat.centre[1] + boat.radius * Math.sin(a) - seaOrigin[1];
      // Heading along the circle (anticlockwise seen from above: +x towards +z).
      const heading = a + Math.PI / 2;
      f32.set([x, z, heading, this.options.gravity * boat.draft, boat.length, boat.beam, this.feedback ? 1 : 0, 0], base + 4);
      boatView = [x, z, heading, 1, boat.length, boat.beam, boat.draft, 0];
    } else {
      f32.set([0, 0, 0, 0, 1, 1, this.feedback ? 1 : 0, 0], base + 4);
    }
    f32.set([domain[0], domain[2], this.options.zone, this.forcing ? this.presence : 0], base + 12);
    f32.set([wrappedOrigin[0], wrappedOrigin[1], this.options.level, ramp], base + 16);
    view.set(boatView, WAKE_LEVELS * 8);
    this.device.queue.writeBuffer(this.uniforms, 0, this.scratch);
    this.device.queue.writeBuffer(this.view, 0, view);
    const stones = new Float32Array((MAX_IMPULSES + 1) * 4);
    stones[0] = this.pending.length;
    this.pending.forEach(([x, z, r, d], i) => stones.set([x, z, r, d], 4 * (i + 1)));
    this.device.queue.writeBuffer(this.stones, 0, stones);
  }

  /** The frame's work, into a compute pass (after the renderer's field and sea edge are made). */
  encode(pass: GPUComputePassEncoder): void {
    const pc = this.pipelines;
    const k = this.kernels;
    const g = WAKE_N / WG;
    const L = WAKE_LEVELS;
    if (this.shifted) for (let l = L - 1; l >= 0; l--) pc.run(pass, k.init[l]!, g, g);
    if (this.pending.length > 0) {
      pc.run(pass, k.impulse, g, g, L);
      this.pending = [];
    }
    for (let s = 0; s < this.substeps; s++) {
      if (this.forcing) pc.run(pass, k.force, g, g);
      for (let l = 1; l < L; l++) pc.run(pass, k.restrict[l]!, g, g);
      pc.run(pass, k.phi, g, g, L);
      pc.run(pass, k.parts, g, g, L);
      for (let l = L - 1; l >= 0; l--) pc.run(pass, k.cascade[l]!, g, g);
      pc.run(pass, k.eta, g, g, L);
      for (let l = L - 1; l >= 0; l--) pc.run(pass, k.sponge[l]!, g, g);
    }
    pc.run(pass, k.publish, g, g, L);
    if (k.departure) {
      const [w, h] = [this.options.departure!.width, this.options.departure!.height];
      pc.run(pass, k.departure, Math.ceil(w / WG), Math.ceil(h / WG));
    }
  }

  /** Each level's largest |eta| and |phi|, and level 0's RMS eta in a band `band` (m) wide
   * outside the tank (a debugging aid: one GPU round trip). */
  async extremes(band = 2): Promise<{ eta: number; phi: number; ring?: number }[]> {
    const size = this.state.size;
    const staging = this.device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(this.state, 0, staging, 0, size);
    this.device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const v = new Float32Array(staging.getMappedRange());
    const out: { eta: number; phi: number; ring?: number }[] = [];
    const per = WAKE_N * WAKE_N;
    for (let l = 0; l < WAKE_LEVELS; l++) {
      let eta = 0;
      let phi = 0;
      for (let i = l * per; i < (l + 1) * per; i++) {
        eta = Math.max(eta, Math.abs(v[2 * i]!));
        phi = Math.max(phi, Math.abs(v[2 * i + 1]!));
      }
      out.push({ eta, phi });
    }
    {
      const { corner, offset } = this.placed[0]!;
      const h = this.options.h0;
      const [dx, , dz] = this.options.domain;
      let sum = 0;
      let count = 0;
      for (let j = 0; j < WAKE_N; j++)
        for (let i = 0; i < WAKE_N; i++) {
          const x = corner[0] + (i + 0.5) * h;
          const z = corner[1] + (j + 0.5) * h;
          const out = Math.max(-x, x - dx, -z, z - dz);
          if (out <= 0 || out > band) continue;
          const e = v[2 * (((i + offset[0]) & (WAKE_N - 1)) + WAKE_N * ((j + offset[1]) & (WAKE_N - 1)))]!;
          sum += e * e;
          count++;
        }
      out[0]!.ring = Math.sqrt(sum / Math.max(count, 1));
    }
    staging.unmap();
    staging.destroy();
    return out;
  }

  destroy(): void {
    for (const b of [this.state, this.parts, this.low, this.uniforms, this.stones, this.view, ...this.selectors]) b.destroy();
    this.texture.destroy();
  }
}
