// Fire: a low-Mach-number combustion solver on an open MAC grid, every step on the GPU --
// the physics of NIST's FDS, reduced to what runs at interactive rates.
//
//   q  = (T, fuel, smoke, steam) per cell; q2 = (oxygen, -, -, -). T in kelvin; fuel in units
//        of FUEL_KG kg/m^3 of wood volatiles; oxygen relative to ambient air's 0.28 kg/m^3;
//        steam in kg/m^3 of water vapour.
//   Combustion: single-step, stoichiometric -- fuel + oxygen -> heat, soot, water vapour --
//     at the eddy-dissipation rate 1/tau_mix, tau_mix = max(tau_chem, min(tau_u, tau_g))
//     (subgrid mixing, FDS). The flame's length and temperature come out of how fast air is
//     entrained, not from a cap.
//   Energy: heat goes into the gas at its own density; radiation is optically thin from soot
//     and hot gas, 4 sigma kappa (T^4 - Ta^4). Temperature mixes as density (1/T) -- both in
//     advection (core's harmonic sampling) and in subgrid diffusion.
//   Momentum: buoyancy g (T - Ta)/Ta (exact for an ideal gas); a variable-density projection
//     (face coefficient 1/rho = T/Ta) whose target divergence is the ideal-gas expansion
//     (1/T) DT/Dt; subgrid (Smagorinsky) mixing of scalars, and optionally of momentum.
//   Solid fuel: per cell (see fuelSource) -- logs, branches, grass as bulk density with their
//     surface per volume; pyrolysis, char, moisture, radiation from every flame, form drag.
//   Water: droplets and wet ground exchange heat, steam and volume through `exchange`.
// Checked against fire-plume correlations by scripts/validate.ts (Heskestad flame height,
// McCaffrey centreline velocity and temperature, radiative fraction) -- see
// docs/fire-physics-validation.md. Vorticity confinement and curl-noise turbulence remain
// as art-directable detail.
// Transport: MacCormack (core's Advector). Pressure: webgpu-compute-kit's MGPCG.
//
// Boundaries: a solid floor (y = 0); the sides and top are open -- p = 0 beyond them, so air
// is entrained through the sides and smoke leaves through the top, the way a fire outdoors
// behaves. A sphere obstacle can be moved through the domain (its faces are walls moving at
// its velocity). Emitters inject fuel, heat, smoke and velocity.
//
// Step order:  advect u | emit | curl, flags, nu_t | confinement + turbulence | face forces,
//              walls, beta | divergence | pressure | project | advect q, q2 | ground | combust
import { computePipeline, sharedKitPipelines } from "../stack/pipelines.js";
import { activityBlocks, activityDims, activityWgsl } from "../grid/activity.js";
import { Advector } from "../grid/advect.js";
import { CONFINEMENT_WGSL, CURL_WGSL } from "../grid/vorticity.js";
import { Grid, faceSamplerWgsl, gridWgsl } from "../grid/grid.js";
import { NOISE_WGSL } from "../grid/noise.js";
import { GridPoissonSolver, POISSON_SCALAR, PipelineCache, type BoundKernel, type StagedWrites, type TimestampProfiler } from "webgpu-compute-kit";
import { objectsWgsl, buildMeshSdf, rotationMatrix, MAX_OBJECTS, OBJECT_FLOATS, DEFAULT_BURN, type MeshSdf, type SceneObject, type Mesh } from "./objects.js";
import type { TreeSpec } from "./tree.js";
import { SURFACE_CELL, SURFACE_TEXELS } from "../stack/surface.js";
import { FUEL_DIAMETER_WGSL, FUEL_KIND_LIST, FUEL_KINDS, WOOD_CP, WOOD_DENSITY, type FuelDeposit, type FuelKindName, type FuelPiece } from "./fuel.js";

export const MAX_EMITTERS = 96;
/** Floats per emitter in the parameter block (posR, velFuel, misc, ext, more). */
const EMITTER_FLOATS = 20;
/** Atomic i32 channels a cell in the exchange buffer (EX_STRIDE in WGSL). */
const EXCHANGE_CHANNELS = 5;
const WG = 64;

export type EmitterShape = "sphere" | "box";

export interface Emitter {
  /** Centre in metres (box space: min corner at the origin, y up). */
  position: [number, number, number];
  /** Sphere radius, or box half-extents (m). */
  radius: number;
  halfExtents?: [number, number, number];
  shape?: EmitterShape;
  /** Fuel added per second inside the emitter (fraction/s). */
  fuel: number;
  /** Temperature it holds its core at (K): an igniter. Ambient = no ignition. */
  temperature: number;
  /** Smoke added per second (independent of combustion soot). */
  smoke?: number;
  /** Velocity it imposes inside itself (m/s). */
  velocity?: [number, number, number];
  /** 0..1: animated noise breaking up the emission (flicker). */
  flicker?: number;
  /** Fluctuation in the velocity it imposes, as a fraction of it (0.3 = +-30% in speed and direction), in lumps
   * ~0.3 m across carried out with the flow: a jet torn through a broken opening leaves already turbulent, which
   * a force can't start in time (bending a 30 m/s front over 0.3 m takes ~3000 m/s^2). */
  gust?: number;
  /** Mass (kg/m^3 per second) added to the fourth channel, which a dry scene uses for dust (brick and mortar
   * dust from a blast: give it `steamBuoyancy` < 0, heavier than air, and render it with the look's
   * `vapour: "dust"`). Default 0. */
  dust?: number;
}

export interface FireParams {
  ambient: number;
  ignition: number;
  burnRate: number;
  heatRelease: number;
  /** Burning never heats gas past this (K): adiabatic flame temperature, ~2200-2400 for hydrocarbons in air. */
  maxTemperature: number;
  /** Lift on water vapour per kg/m^3 (g units): steam is lighter than air. */
  steamBuoyancy: number;
  /** Steam mixing away into the air (1/s). */
  steamDecay: number;
  /** Heat transfer between the gas and the ground's fuel bed (W/m^2K). */
  groundBoil: number;
  /** Ground water (kg/m^2) that fully quenches a fuel bed. */
  wetQuench: number;
  /** Ground water soaking away / drying without boiling (1/s). */
  groundDrying: number;
  /** Scale on the fuel's pyrolysis (1 = ~0.012 kg/m^2 s per square metre of hot wood surface). */
  pyrolysisRate: number;
  /** Gas fuel units per kg/m^3 of volatiles (sets their heat: ~15 MJ/kg for wood gas). */
  fuelPerKg: number;
  /** Heat the burning char puts back into the bed per kg pyrolysed (J/kg). */
  charHeat: number;
  /** Where pyrolysis starts (K). */
  pyrolysisTemperature: number;
  /** Height of the fuel bed (m): the volatiles come out through it -- 0.1 grass, 0.3-0.6 logs. */
  bedHeight: number;
  /** Radiation: absorption of the hot gas (H2O, CO2) (1/m) and of soot (1/m per smoke unit). */
  gasAbsorption: number;
  sootAbsorption: number;
  /** How far (m) a hot cell looks through the smoke around it for where its radiation goes. 0: every
   * cell radiates as if alone in clear air (optically thin), right for thin flames. A sooty fireball is
   * optically thick: its inside sees only more glowing soot and keeps its heat, its skin radiates to
   * the sky and cools -- the dark sooty mantle round a bright core. ~1-2 m. */
  radiationReach: number;
  /** Smagorinsky constant of the subgrid turbulence (0 = none). */
  smagorinsky: number;
  /** Low-Mach variable-density projection (hot gas is light: 1/rho = T/Ta on the faces). */
  variableDensity: boolean;
  /** Drag of the fuel bed as a porous medium (1/m: rate = drag |u|): ~5-20 a log pile. */
  bedDrag: number;
  /** Explicit subgrid viscosity on momentum, as a fraction of nu_t. 0: the advection's own
   * numerical dissipation stands in for it (implicit LES); scalars always get nu_t / Pr_t. */
  momentumViscosity: number;
  sootYield: number;
  expansion: number;
  cooling: number;
  smokeDecay: number;
  fuelDecay: number;
  buoyancy: number;
  smokeWeight: number;
  vorticity: number;
  turbulence: number;
  /** Spatial frequency of the turbulence (1/m). */
  turbulenceScale: number;
  /** Shaping (art direction over the physics, 0 = off): a blocky random force in hot gas (m/s^2)... */
  disturbance: number;
  /** ...in blocks this big (m)... */
  disturbanceScale: number;
  /** ...and a force along the temperature gradient at flame edges that tears licks (m/s^2). */
  shredding: number;
  /** Velocity damping (1/s). */
  damping: number;
  wind: [number, number, number];
  /** How fast the air relaxes toward the wind (1/s). */
  windStrength: number;
  /** MacCormack (true) or plain semi-Lagrangian. */
  maccormack: boolean;
}

export const DEFAULT_PARAMS: FireParams = {
  ambient: 300,
  ignition: 600,
  burnRate: 1000,
  heatRelease: 1250,
  maxTemperature: 3000,
  steamBuoyancy: 0.6,
  steamDecay: 0,
  groundBoil: 40,
  wetQuench: 0.6,
  groundDrying: 0.02,
  pyrolysisRate: 1,
  fuelPerKg: 7.5,
  charHeat: 6e5,
  pyrolysisTemperature: 550,
  bedHeight: 0.3,
  gasAbsorption: 0.1,
  radiationReach: 0,
  sootAbsorption: 1.0,
  smagorinsky: 0.17,
  variableDensity: true,
  bedDrag: 3,
  momentumViscosity: 0.15,
  sootYield: 0.6,
  expansion: 1,
  cooling: 0,
  smokeDecay: 0.08,
  fuelDecay: 0.02,
  buoyancy: 1,
  smokeWeight: 0.4,
  vorticity: 6,
  turbulence: 6,
  turbulenceScale: 2.2,
  disturbance: 0,
  disturbanceScale: 0.1,
  shredding: 0,
  damping: 0.05,
  wind: [0, 0, 0],
  windStrength: 0.4,
  maccormack: true,
};

/** A patch of fuel spread over the ground (grass, brush, litter). */
export interface FuelBed {
  kind: FuelKindName;
  /** Centre (x, z), metres. */
  center: [number, number];
  /** A disc of this radius, or a rectangle of these half-extents (m). */
  radius?: number;
  halfExtents?: [number, number];
  /** kg/m^2; default the kind's. */
  load?: number;
  /** kg water per kg fuel; default the kind's. */
  moisture?: number;
  /** Pile height (m); default the kind's. */
  height?: number;
  /** 0..1 how uneven the load is. */
  patchiness?: number;
  /** Fraction of water landing on it that runs off; default the kind's. */
  runoff?: number;
  /** Start part of it burning: a disc this hot (K). */
  ignite?: { center: [number, number]; radius: number; temperature: number };
}

export interface Obstacle {
  center: [number, number, number];
  radius: number;
  velocity: [number, number, number];
}

export const PARAMS_WGSL = /* wgsl */ `
struct Emitter { posR: vec4f, velFuel: vec4f, misc: vec4f, ext: vec4f, more: vec4f }
struct Params {
  a: vec4f,          // dt, dx, invDx, time
  b: vec4f,          // ambient T, ignition T, burnRate, heatRelease
  c: vec4f,          // sootYield, expansion (1 = ideal gas), extra cooling (1/s), disturbance block (cells)
  d: vec4f,          // smokeDecay, fuelDecay, buoyancy, smokeWeight
  e: vec4f,          // vorticity, turbulence, turbulenceScale (1/cell), damping
  f: vec4f,          // temperature ceiling (safety), steam buoyancy, steam decay, radiation reach (cells; 0 = optically thin)
  g: vec4f,          // gas-bed heat transfer (W/m^2K), water that fully quenches fuel (kg/m^2), drying (1/s), 0
  h: vec4f,          // pyrolysis rate (kg/m^2s), fuel units per kg/m^3, char heat into bed (J/kg), pyrolysis T (K)
  i: vec4f,          // fuel-bed (pile) height (m), ignite spot x, z, radius (cells; radius 0 = none)
  j: vec4f,          // gas absorption (1/m), soot absorption (1/m per unit), Smagorinsky C_s, physical projection (1/0)
  k: vec4f,          // fuel-bed drag (1/m), momentum eddy-viscosity factor, disturbance (m/s^2), shredding (m/s^2)
  wind: vec4f,       // m/s xyz, strength
  obstacle: vec4f,   // centre (cells) xyz, radius (cells); radius <= 0: none
  obstacleVel: vec4f,// m/s xyz, emitter count
  emitters: array<Emitter, ${MAX_EMITTERS}>,
}
@group(0) @binding(0) var<uniform> P: Params;
fn dt() -> f32 { return P.a.x; }
fn ambientT() -> f32 { return P.b.x; }
fn ambientQ() -> vec4f { return vec4f(P.b.x, 0.0, 0.0, 0.0); }
// Exchange with things that are not gas (water droplets, the liquid, wet ground): per cell,
// fixed-point atomics, applied and cleared by combust. Heat removed in K, steam added in
// kg/m^3, a volume source in 1/s (steam expanding as it forms).
const EX_STRIDE = ${EXCHANGE_CHANNELS}u;   // channels: heat, steam, volume, water, fuel gas (packed: 20 B a cell, so a film-scale
                        // grid stays under the 2 GiB storage binding to ~107 M cells; it was 32 B, the limit at res 384)
const EX_HEAT = 100.0;
const EX_FUEL = 10000.0;
const EX_STEAM = 100000.0;
const EX_VOLUME = 1000.0;
const EX_WATER = 100000.0;
const LATENT = 2.257e6;   // J/kg, water at 373 K
const CP_AIR = 1005.0;    // J/(kg K)
const R_VAPOUR = 461.5;   // J/(kg K)
fn airDensity(T: f32) -> f32 { return 1.2 * 300.0 / max(T, 200.0); }
/** Volume (m^3) one kg of steam takes at temperature T and 1 atm. */
fn steamVolume(T: f32) -> f32 { return R_VAPOUR * max(T, 373.0) / 101325.0; }
`;

const PARAMS_FLOATS = 56 + MAX_EMITTERS * EMITTER_FLOATS;

/** Solids per cell, from the flags the solids kernel writes (bits 8-15: 0 none, 1..8 scene
 * object index + 1, 254 the terrain, 255 the ball; bits 16-31: the column's first cell above the
 * terrain). Needs a \`flags: array<u32>\` binding. */
const SOLID_WGSL = /* wgsl */ `
const TERRAIN = 254u;
fn solidOf(c: vec3i) -> u32 { if (!inGrid(c)) { return 0u; } return (flags[cellIndex(c)] >> 8u) & 255u; }
fn isSolid(c: vec3i) -> bool { return solidOf(c) != 0u; }
fn floorJ(x: i32, z: i32) -> i32 { return i32(flags[cellIndex(vec3i(x, 0, z))] >> 16u); }
`;

/** The terrain under the window, per column: its height above the window's floor (m; 0 flat).
 * Needs a \`floorH: array<f32>\` binding. */
const FLOOR_WGSL = /* wgsl */ `
fn floorAt(x: i32, z: i32) -> f32 { return floorH[u32(clamp(x, 0, i32(NX) - 1)) + NX * u32(clamp(z, 0, i32(NZ) - 1))]; }
// the column's first cell above the terrain (cells whose centre is under it are solid)
fn floorCell(x: i32, z: i32) -> i32 { return min(i32(ceil(floorAt(x, z) / P.a.y - 0.5)), i32(NY) - 1); }
`;

/** The activity buffer (core activity.ts) bound read-only at `binding`, with its helpers. */
function act(grid: Grid, binding: number): string {
  return `@group(0) @binding(${binding}) var<storage, read> actv: array<u32>;\n${activityWgsl(grid)}`;
}
/** A block counts down from this once nothing interesting is in or next to it (steps). */
const ACTIVE_HOLD = 8;
/** A step's slices (FireSolver.encodeSlice). */
export const STEP_SLICES = 4;

function linearEntry(count: string, body: string): string {
  return /* wgsl */ `
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let id = gid.x + gid.y * nwg.x * ${WG}u;
  if (id >= ${count}) { return; }
${body}
}`;
}

/** Emitter mask at point p (cell units), with flicker noise. */
export const EMITTER_WGSL = /* wgsl */ `
fn emitterMask(e: Emitter, p: vec3f) -> f32 {
  var m = 0.0;
  if (e.misc.y < 0.5) {
    let d = distance(p, e.posR.xyz);
    m = 1.0 - smoothstep(0.55 * e.posR.w, e.posR.w, d);
  } else {
    let q = abs(p - e.posR.xyz) - e.ext.xyz;
    let d = length(max(q, vec3f(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
    m = 1.0 - smoothstep(-1.0, 1.0, d);
  }
  if (m <= 0.0 || e.misc.z <= 0.0) { return m; }
  let n = gnoised(p * 0.35 + vec3f(0.0, -P.a.w * 3.0, P.a.w * 0.7)).x;
  return m * clamp(1.0 - e.misc.z + e.misc.z * (0.55 + 1.4 * n), 0.0, 1.0);
}
`;

function emitSource(grid: Grid): string {
  return `${gridWgsl(grid)}${PARAMS_WGSL}${NOISE_WGSL}${EMITTER_WGSL}
@group(0) @binding(1) var<storage, read_write> q: array<vec4f>;
@group(0) @binding(2) var<storage, read> ground: array<vec4f>;
${act(grid, 3)}
${objectsWgsl(4, 5)}
@group(0) @binding(6) var<storage, read> floorH: array<f32>;
${FLOOR_WGSL}
${linearEntry("CELLS", `  let c = cellCoords(id);
  if (cellActivity(c) < 2u) { return; }
  let p = vec3f(c) + 0.5;
  var s = q[id];
  // a soaked fuel bed neither gives off fuel nor holds its ignition; only near the ground
  // (water beyond what the fuel itself holds -- wetter than green wood, ~50% -- counts as soaking)
  let gcol = ground[u32(c.x) + NX * u32(c.z)];
  let soaked = clamp((gcol.x - 0.5 * gcol.z) / max(P.g.y, 1e-6), 0.0, 1.0) * (1.0 - smoothstep(0.25, 0.45, (f32(c.y) + 0.5) * P.a.y - floorAt(c.x, c.z)));
  let n = u32(P.obstacleVel.w);
  for (var i = 0u; i < n; i = i + 1u) {
    let e = P.emitters[i];
    let m = emitterMask(e, p);
    if (m <= 0.0) { continue; }
    s.y = s.y + e.velFuel.w * dt() * m * (1.0 - soaked);
    s.x = max(s.x, ambientT() + (e.misc.x - ambientT()) * m * (1.0 - soaked));
    s.z = s.z + e.misc.w * dt() * m;
    s.w = s.w + e.more.x * dt() * m;
  }
  // burning objects: their surface gives off fuel and heat, in a shell just outside it
  let pw = p * P.a.y;
  for (var i = 0u; i < objCount(); i = i + 1u) {
    if (objMode(i) != 1u || !objNear(i, pw, O.list[i].emit.z + P.a.y)) { continue; }
    let d = objDist(i, pw);
    let th = max(O.list[i].emit.z, 1.5 * P.a.y);
    if (d <= 0.0 || d >= th) { continue; }
    let flick = 0.6 + 0.8 * gnoised(p * 0.5 + vec3f(0.0, -P.a.w * 2.5, 0.0)).x;
    let m = (1.0 - d / th) * clamp(flick, 0.0, 1.4) * (1.0 - soaked);
    let em = O.list[i].emit;
    s.y = s.y + em.x * dt() * m;
    s.x = max(s.x, ambientT() + (em.y - ambientT()) * min(m, 1.0));
    s.z = s.z + em.w * dt() * m;
  }
  q[id] = s;`)}`;
}

/** Curl into curl[] (w, |w|), and the Poisson flags (bit 0 = fluid unknown). */
function curlSource(grid: Grid): string {
  return `${gridWgsl(grid)}${PARAMS_WGSL}
@group(0) @binding(1) var<storage, read> vel: array<f32>;
@group(0) @binding(2) var<storage, read_write> curl: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> nut: array<f32>;
${act(grid, 4)}
${faceSamplerWgsl("vel")}${CURL_WGSL}
${linearEntry("CELLS", `  let c = cellCoords(id);
  if (cellActivity(c) < 2u) { return; }
  let w = curlAt(c, P.a.z);
  curl[id] = vec4f(w, length(w));
  // Smagorinsky eddy viscosity nu_t = (C_s dx)^2 |S|, |S| = sqrt(2 S:S) from the resolved
  // velocity gradient (central differences of the cell-centred velocity)
  let k = 0.5 * P.a.z;
  let gx = (centreVelocity(c + vec3i(1, 0, 0)) - centreVelocity(c - vec3i(1, 0, 0))) * k;
  let gy = (centreVelocity(c + vec3i(0, 1, 0)) - centreVelocity(c - vec3i(0, 1, 0))) * k;
  let gz = (centreVelocity(c + vec3i(0, 0, 1)) - centreVelocity(c - vec3i(0, 0, 1))) * k;
  let sxy = 0.5 * (gy.x + gx.y);
  let sxz = 0.5 * (gz.x + gx.z);
  let syz = 0.5 * (gz.y + gy.z);
  let s2 = gx.x * gx.x + gy.y * gy.y + gz.z * gz.z + 2.0 * (sxy * sxy + sxz * sxz + syz * syz);
  let cs = P.j.z * P.a.y;
  nut[id] = cs * cs * sqrt(2.0 * s2);`)}`;
}

/** Confinement + turbulence per cell into force[] (m/s^2). */
function forceSource(grid: Grid): string {
  return `${gridWgsl(grid)}${PARAMS_WGSL}${NOISE_WGSL}
@group(0) @binding(1) var<storage, read> curl: array<vec4f>;
@group(0) @binding(2) var<storage, read> q: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> force: array<vec4f>;
${act(grid, 4)}
${CONFINEMENT_WGSL}
${linearEntry("CELLS", `  let c = cellCoords(id);
  if (cellActivity(c) < 2u) { return; }
  let s = q[id];
  let heat = clamp((s.x - ambientT()) / 900.0, 0.0, 1.0);
  let presence = clamp(heat + 0.5 * s.z, 0.0, 1.0);
  var f = confinementAt(c, P.e.x * presence, P.a.y);
  if (P.e.y > 0.0 && heat > 0.01) {
    let t = P.a.w;
    let p = (vec3f(c) + 0.5) * P.e.z + vec3f(0.0, -1.3 * t, 0.37 * t);
    f = f + P.e.y * heat * curlNoise(p, 2);
  }
  // Art direction on top of the physics (Houdini Pyro's shaping set), each masked by the heat:
  // disturbance -- a blocky random kick, re-rolled ~8 times a second, that breaks a smooth
  // flame into licks; shredding -- along the temperature gradient at the flame's edges, out
  // where it is hotter than the threshold and in where cooler, tearing the flame sheet
  if (P.k.z > 0.0 && heat > 0.02) {
    let block = vec3i(floor(vec3f(c) / max(P.c.w, 1.0)));
    let tick = u32(P.a.w * 8.0);
    let hsh = vec3u(block + vec3i(4096)) * vec3u(73856093u, 19349663u, 83492791u);
    let seed = hsh.x ^ hsh.y ^ hsh.z ^ (tick * 2654435761u);
    let r = vec3f(f32(seed & 1023u), f32((seed >> 10u) & 1023u), f32((seed >> 20u) & 1023u)) / 511.5 - 1.0;
    f = f + P.k.z * smoothstep(0.02, 0.3, heat) * r;
  }
  if (P.k.w > 0.0 && heat > 0.02) {
    var grad = vec3f(0.0);
    for (var a = 0; a < 3; a = a + 1) {
      var o = vec3i(0); o[a] = 1;
      let hp = clamp((q[cellIndex(clamp(c + o, vec3i(0), DIMS - 1))].x - ambientT()) / 900.0, 0.0, 1.0);
      let hm = clamp((q[cellIndex(clamp(c - o, vec3i(0), DIMS - 1))].x - ambientT()) / 900.0, 0.0, 1.0);
      grad[a] = hp - hm;
    }
    let edge = 4.0 * heat * (1.0 - heat);
    if (dot(grad, grad) > 1e-8) { f = f + P.k.w * edge * select(-1.0, 1.0, heat > 0.5) * normalize(grad); }
  }
  force[id] = vec4f(f, 0.0);`)}`;
}

/** Face update: buoyancy, cell forces, emitter velocity, wind, damping; walls; beta. */
function faceSource(grid: Grid): string {
  return `${gridWgsl(grid)}${PARAMS_WGSL}${NOISE_WGSL}${EMITTER_WGSL}
@group(0) @binding(1) var<storage, read_write> vel: array<f32>;
@group(0) @binding(2) var<storage, read> q: array<vec4f>;
@group(0) @binding(3) var<storage, read> force: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> beta: array<f32>;
@group(0) @binding(5) var<storage, read> velPrev: array<f32>;
@group(0) @binding(6) var<storage, read> nut: array<f32>;
@group(0) @binding(7) var<storage, read> fuel: array<vec4f>;
@group(0) @binding(8) var<storage, read> fuelX: array<vec4f>;
${act(grid, 9)}
@group(0) @binding(10) var<storage, read> flags: array<u32>;
${SOLID_WGSL}
${objectsWgsl(11, null)}
${FUEL_DIAMETER_WGSL}
/** Fuel surface per volume (m^2/m^3) in a cell, 0 outside. */
fn cellA(c: vec3i) -> f32 {
  if (!inGrid(c)) { return 0.0; }
  let i = cellIndex(c);
  let d = fuelDiameter(fuelX[i]);
  if (fuel[i].x <= 0.0 || d <= 0.0) { return 0.0; }
  return min(4.0 * fuel[i].x / (${WOOD_DENSITY}.0 * d), 2000.0);
}
fn cellQ(c: vec3i) -> vec4f { if (inGrid(c)) { return q[cellIndex(c)]; } return ambientQ(); }
// (the force buffer is scratch shared with advection: only active cells hold forces)
fn cellF(c: vec3i) -> vec3f { if (inGrid(c) && cellActivity(c) >= 2u) { return force[cellIndex(c)].xyz; } return vec3f(0.0); }
${linearEntry("FACES", `  let fc = faceCoords(id);
  let axis = u32(fc.w);
  let f = fc.xyz;
  if (faceActivity(axis, f) < 2u) { return; }
  var lo = f;
  lo[axis] = lo[axis] - 1;
  let hi = f;
  // walls: the floor, and faces touching the obstacle (moving at its velocity)
  let floorFace = axis == 1u && f.y == 0;
  let sLo = solidOf(lo);
  let sHi = solidOf(hi);
  let solidLo = sLo != 0u;
  let solidHi = sHi != 0u;
  if (floorFace) { vel[id] = 0.0; beta[id] = 0.0; return; }
  if (solidLo || solidHi) {
    // a wall moving with what it belongs to: the ball, or an object (turning, too)
    let k = max(sLo, sHi);
    var wv = P.obstacleVel.xyz;
    if (k == TERRAIN) { wv = vec3f(0.0); } else if (k != 255u) { wv = objVel(k - 1u, facePos(axis, f) * P.a.y); }
    vel[id] = wv[axis];
    beta[id] = 0.0;
    return;
  }
  let qa = cellQ(lo);
  let qb = cellQ(hi);
  // low-Mach variable density: the projection's face coefficient is 1/rho, relative to
  // ambient air T/Ta -- hot gas is light and the same pressure push moves it further
  beta[id] = select(1.0, 0.5 * (qa.x + qb.x) / ambientT(), P.j.w > 0.5);
  var a = 0.5 * (cellF(lo)[axis] + cellF(hi)[axis]);
  if (axis == 1u) {
    // the face's density is the mean of its cells' (harmonic in T)
    let T = 2.0 / (1.0 / max(qa.x, 1.0) + 1.0 / max(qb.x, 1.0));
    let smoke = 0.5 * (qa.z + qb.z);
    // water vapour (18 g/mol) is lighter than air (29 g/mol): steam rises even when not hot
    let steam = 0.5 * (qa.w + qb.w);
    a = a + 9.81 * (P.d.z * (T - ambientT()) / ambientT() - P.d.w * smoke + P.f.y * steam);
  }
  var u = vel[id] + dt() * a;
  // subgrid eddy viscosity on momentum (explicit, from this step's advected velocity)
  var nuF = 0.0;
  if (inGrid(lo)) { nuF = nuF + 0.5 * nut[cellIndex(lo)]; }
  if (inGrid(hi)) { nuF = nuF + 0.5 * nut[cellIndex(hi)]; }
  let kv = min(P.k.y * nuF * dt() / (P.a.y * P.a.y), 0.15);
  if (kv > 0.0) {
    let fd = faceDims(axis);
    var lapU = 0.0;
    let u0 = velPrev[id];
    for (var n = 0; n < 6; n = n + 1) {
      var nf = f;
      nf[n / 2] = nf[n / 2] + select(-1, 1, (n & 1) == 1);
      if (any(nf < vec3i(0)) || any(nf >= fd)) { continue; }
      lapU = lapU + velPrev[faceIndex(axis, nf)] - u0;
    }
    u = u + kv * lapU;
  }
  u = u + (P.wind[axis] - u) * (1.0 - exp(-P.wind.w * dt()));
  u = u * exp(-P.e.w * dt());
  // fuel is a porous medium (a log pile, a grass layer, a canopy): form drag on its surface,
  // rate = C_d (A/4) |u| -- A/4 being the frontal area per volume -- slows the air through it,
  // so a pile's inside stays fuel-rich and wind is calmer in the grass than above it
  let Af = 0.5 * (cellA(lo) + cellA(hi));
  if (Af > 0.0) { u = u * exp(-P.k.x * 0.25 * Af * abs(u) * dt()); }
  let p = facePos(axis, f);
  let n = u32(P.obstacleVel.w);
  for (var i = 0u; i < n; i = i + 1u) {
    let e = P.emitters[i];
    let m = emitterMask(e, p);
    if (m > 0.0 && dot(e.velFuel.xyz, e.velFuel.xyz) > 0.0) {
      var ve = e.velFuel.xyz;
      if (e.ext.w > 0.0) {
        // lumps of three sizes (~0.9, 0.3 and 0.15 m), scrolled through the emitter at its own speed so they
        // leave with the gas: big rolls with smaller ones riding on them, not one size of cauliflower
        let sp = length(ve);
        let k = P.a.y / 0.3;
        let pn = (p - ve * (P.a.w / P.a.y)) * k + vec3f(f32(i) * 17.3, 0.0, 0.0);
        let g = 0.6 * gnoised(pn * 0.23).x + 0.45 * gnoised(pn * 0.7).x + 0.3 * gnoised(pn * 1.4 + 5.1).x;
        let c = 0.6 * curlNoise(pn * 0.33, 1) + 0.45 * curlNoise(pn, 2) + 0.25 * curlNoise(pn * 2.0 + 3.7, 1);
        ve = ve * (1.0 + e.ext.w * g) + sp * e.ext.w * 0.6 * c;
      }
      u = mix(u, ve[axis], m);
    }
  }
  vel[id] = u;`)}`;
}

function divergenceSource(grid: Grid): string {
  return `${gridWgsl(grid)}${PARAMS_WGSL}
@group(0) @binding(1) var<storage, read> vel: array<f32>;
@group(0) @binding(2) var<storage, read> flags: array<u32>;
@group(0) @binding(3) var<storage, read> expansionSrc: array<f32>;
@group(0) @binding(4) var<storage, read_write> rhs: array<f32>;
${act(grid, 5)}
${linearEntry("CELLS", `  if (cellActivity(cellCoords(id)) == 0u) { return; }
  if ((flags[id] & 1u) == 0u) { rhs[id] = 0.0; return; }
  let c = cellCoords(id);
  let div = vel[faceIndex(0u, c + vec3i(1, 0, 0))] - vel[faceIndex(0u, c)]
          + vel[faceIndex(1u, c + vec3i(0, 1, 0))] - vel[faceIndex(1u, c)]
          + vel[faceIndex(2u, c + vec3i(0, 0, 1))] - vel[faceIndex(2u, c)];
  rhs[id] = expansionSrc[id] * P.a.y - div;`)}`;
}

function projectSource(grid: Grid): string {
  return `${gridWgsl(grid)}${PARAMS_WGSL}
@group(0) @binding(1) var<storage, read_write> vel: array<f32>;
@group(0) @binding(2) var<storage, read> beta: array<f32>;
@group(0) @binding(3) var<storage, read> pressure: array<f32>;
@group(0) @binding(4) var<storage, read> flags: array<u32>;
${act(grid, 5)}
fn pAt(c: vec3i) -> f32 {
  if (!inGrid(c)) { return 0.0; }
  let i = cellIndex(c);
  return select(0.0, pressure[i], (flags[i] & 1u) != 0u);
}
${linearEntry("FACES", `  let fc = faceCoords(id);
  if (faceActivity(u32(fc.w), fc.xyz) < 2u) { return; }
  if (beta[id] == 0.0 || dt() <= 0.0) { return; }
  let axis = u32(fc.w);
  var lo = fc.xyz;
  lo[axis] = lo[axis] - 1;
  vel[id] = vel[id] - beta[id] * (pAt(fc.xyz) - pAt(lo));`)}`;
}

/** Wood volatiles burning in air (per unit of the fuel field, 1 unit = FUEL_KG kg/m^3):
 * ~1.4 kg O2 per kg (stoichiometric air/fuel ~6) and ~0.6 kg water vapour per kg. */
const COMBUSTION_WGSL = /* wgsl */ `
const FUEL_KG = 0.133;
const O2_PER_FUEL = 0.133 * 1.4 / 0.28;
const H2O_PER_FUEL = 0.133 * 0.6;
`;

function combustSource(grid: Grid): string {
  return `${gridWgsl(grid)}${PARAMS_WGSL}
@group(0) @binding(1) var<storage, read_write> q: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> expansionSrc: array<f32>;
@group(0) @binding(3) var<storage, read_write> reaction: array<vec2f>;
@group(0) @binding(4) var<storage, read_write> exchange: array<atomic<i32>>;
@group(0) @binding(5) var<storage, read_write> q2: array<vec4f>;
// this step's advected fields, unmodified: the neighbours for subgrid diffusion
@group(0) @binding(6) var<storage, read> qPrev: array<vec4f>;
@group(0) @binding(7) var<storage, read> q2Prev: array<vec4f>;
@group(0) @binding(8) var<storage, read> nut: array<f32>;
${act(grid, 9)}
@group(0) @binding(10) var<storage, read> flags: array<u32>;
${SOLID_WGSL}
${COMBUSTION_WGSL}
${linearEntry("CELLS", `  let c = cellCoords(id);
  let ca = cellActivity(c);
  if (ca < 2u) {
    // settling: nothing burning, expanding or arriving here from now on
    if (ca == 1u) {
      expansionSrc[id] = 0.0;
      reaction[id] = vec2f(0.0);
      for (var k = 0u; k < 5u; k = k + 1u) { if (k != 3u) { atomicStore(&exchange[EX_STRIDE * id + k], 0); } }
    }
    return;
  }
  let heatOut = f32(atomicExchange(&exchange[EX_STRIDE * id], 0)) / EX_HEAT;
  let steamIn = f32(atomicExchange(&exchange[EX_STRIDE * id + 1u], 0)) / EX_STEAM;
  let volumeIn = f32(atomicExchange(&exchange[EX_STRIDE * id + 2u], 0)) / EX_VOLUME;
  let fuelIn = f32(atomicExchange(&exchange[EX_STRIDE * id + 4u], 0)) / EX_FUEL;
  if (isSolid(c)) { q[id] = ambientQ(); q2[id] = vec4f(1.0, 0.0, 0.0, 0.0); expansionSrc[id] = 0.0; reaction[id] = vec2f(0.0); return; }
  var s = q[id];
  var o = q2[id];
  let h = dt();
  let Ta = ambientT();
  // subgrid turbulence: the eddies the grid can't resolve mix heat and species like a
  // diffusivity nu_t / Pr_t (Smagorinsky; nu_t from the resolved strain, see curl)
  let Dt = min(nut[id] / 0.5 * h / (P.a.y * P.a.y), 0.15);
  if (Dt > 0.0) {
    var lap = vec4f(0.0);
    var lap2 = vec4f(0.0);
    var lapInvT = 0.0;
    let here = qPrev[id];
    let here2 = q2Prev[id];
    for (var n = 0; n < 6; n = n + 1) {
      var nc = c;
      nc[n / 2] = nc[n / 2] + select(-1, 1, (n & 1) == 1);
      var qn = ambientQ();
      var on = vec4f(1.0, 0.0, 0.0, 0.0);
      if (inGrid(nc)) {
        if (isSolid(nc)) { continue; }
        qn = qPrev[cellIndex(nc)];
        on = q2Prev[cellIndex(nc)];
      } else if (nc.y < 0) {
        continue;
      }
      lap = lap + (qn - here);
      lap2 = lap2 + (on - here2);
      // temperature mixes as density: diffuse 1/T
      lapInvT = lapInvT + (1.0 / max(qn.x, 1.0) - 1.0 / max(here.x, 1.0));
    }
    let invT = 1.0 / max(s.x, 1.0) + Dt * lapInvT;
    s = vec4f(1.0 / max(invT, 1e-6), s.yzw + Dt * lap.yzw);
    o = o + Dt * lap2;
  }
  // continuity: advection moved fuel, soot and steam without the -rho div(u) term, so an
  // expanding region would gain mass every step; dilute by the divergence this step imposed
  // (concentrating no faster than gas cooling 1500 -> 300 K in half a second: -3/s)
  let dilute = exp(-max(expansionSrc[id], -3.0) * h);
  s.y = s.y * dilute;
  s.z = s.z * dilute;
  s.w = s.w * dilute;
  o.x = o.x * dilute;
  // what droplets and the liquid did to this cell since the last step
  let Tin = s.x;
  s.x = max(Ta, s.x - heatOut);
  // (heat arriving counts toward expansion like any other: heated by the wood's volatiles and
  // radiated away again is no net contraction -- uncounted, it was, and the dilution below
  // concentrated soot without bound in soot-choked cells. Cooling by fuel and droplets is left
  // out, as before: in a pile's stagnant interior it reads as endless contraction.)
  let exchanged = max(s.x - Tin, 0.0);
  s.w = s.w + steamIn;
  s.y = s.y + fuelIn;
  var volume = volumeIn;
  // Combustion, single-step and stoichiometric: fuel + oxygen -> heat, soot, water vapour.
  // Burning needs both, so it happens where fuel meets entrained air -- that, not chemistry,
  // sets how long a flame is, and the adiabatic flame temperature comes out by itself.
  // Fuel units: 1 = FUEL_KG kg/m^3 of volatiles; oxygen: 1 = ambient air's (0.28 kg/m^3).
  // How fast: fuel and air in a cell are not mixed at the molecular level -- the subgrid
  // eddies have to bring them together. Eddy dissipation as in NIST's FDS (McGrattan et al.):
  //   tau_mix = max(tau_chem, min(tau_u, tau_g)),  tau_u = 0.028 dx^2 / nu_t (subgrid
  //   turbulence, Deardorff k_sgs), tau_g = sqrt(2 dx / g) (buoyant acceleration)
  // burnRate (1/s) is the chemistry's own rate, 1/tau_chem.
  let ign = smoothstep(P.b.y, P.b.y + 250.0, s.x);
  let canBurn = min(s.y, max(o.x, 0.0) / O2_PER_FUEL);
  let tauU = 0.028 * P.a.y * P.a.y / max(nut[id], 1e-7);
  let tauG = sqrt(2.0 * P.a.y / 9.81);
  let tauMix = max(1.0 / max(P.b.z, 1e-3), min(tauU, tauG));
  let burned = min(canBurn * (1.0 - exp(-ign * h / tauMix)), max(0.0, P.f.x - s.x) / max(P.b.w, 1.0));
  s.y = s.y - burned;
  o.x = o.x - burned * O2_PER_FUEL;
  // the heat goes into the gas at its own density: hot, thin gas heats more per joule
  let heating = P.b.w * burned * s.x / Ta;
  s.x = s.x + heating;
  s.z = s.z + P.c.x * burned;
  s.w = s.w + burned * H2O_PER_FUEL;
  // radiation from soot and hot gas (H2O, CO2), optically thin: 4 sigma kappa (T^4 - Ta^4),
  // through the gas's own heat capacity
  // ...up to the optically thick limit: a cell can't radiate more than its six faces as a
  // blackbody, 6 sigma T^4 / dx per volume, i.e. kappa <= 1.5 / dx
  let kappa = min(P.j.x + P.j.y * max(s.z, 0.0), 1.5 / P.a.y);
  let rhoCp = airDensity(s.x) * CP_AIR;
  // ...net of what comes back: in a thick sooty cloud most of a cell's radiation is absorbed by the soot
  // round it, which sends back (T'/T)^4 as much. Along each of the six axis directions out to the reach,
  // each cell takes its share exp(-tau) (1 - exp(-kappa dx)) and returns that times (T'/T)^4: the net
  // loss is 1 - sum of those. Equally hot soot all round: exp(-optical depth), the inside of a fireball
  // keeps its heat. Cold soot in the way (the unburnt mix pushed out ahead) is a sink like open air --
  // what it absorbs is gone from the hot gas (warming the soot is left out). A wall ends the path.
  var escape = 1.0;
  if (P.f.w > 0.0 && s.x > Ta + 200.0) {
    let reach = i32(min(P.f.w, 32.0));
    let T4 = pow(s.x, 4.0);
    var back = 0.0;
    for (var d = 0; d < 6; d = d + 1) {
      var step = vec3i(0);
      step[d / 2] = select(1, -1, (d & 1) == 1);
      var tr = 1.0;
      var cc = c;
      for (var n = 0; n < reach && tr > 0.003; n = n + 1) {
        cc = cc + step;
        if (!inGrid(cc) || isSolid(cc)) { break; }
        let qn = qPrev[cellIndex(cc)];
        let a = 1.0 - exp(-min(P.j.x + P.j.y * max(qn.z, 0.0), 1.5 / P.a.y) * P.a.y);
        back = back + tr * a * min(pow(qn.x, 4.0) / T4, 1.0) / 6.0;
        tr = tr * (1.0 - a);
      }
    }
    escape = max(1.0 - back, 0.0);
  }
  let radiated = max(min(4.0 * 5.67e-8 * kappa * escape * (pow(s.x, 4.0) - pow(Ta, 4.0)) / rhoCp * h, s.x - Ta), 0.0);
  s.x = s.x - radiated;
  // the burn rate (fuel units/s) and the power this cell radiates (W/m^3), for the renderer and
  // for the radiation reaching the fuel on the ground
  reaction[id] = vec2f(burned / h, radiated * rhoCp / h);
  // optional extra relaxation toward ambient (artistic; 0 is physical)
  let relaxed = (s.x - Ta) * (1.0 - exp(-P.c.z * h));
  s.x = s.x - relaxed;
  // ideal gas at constant pressure: div u = (1/T) DT/Dt -- heating expands, cooling contracts
  let dTdt = (exchanged + heating - radiated - relaxed) / h;
  expansionSrc[id] = clamp(P.c.y * dTdt / max(s.x, Ta) + volume, -20.0, 40.0);
  s.z = s.z * exp(-P.d.x * h);
  s.y = s.y * exp(-P.d.y * h);
  s.w = s.w * exp(-P.f.z * h);
  // no more oxygen than air at this temperature holds
  q2[id] = vec4f(clamp(o.x, 0.0, Ta / max(s.x, Ta)), o.yzw);
  q[id] = s;`)}`;
}

/** Solid fuel, per cell: fuel = (dry bulk density rho_b kg/m^3, temperature K, water kg/m^3,
 * rho_b when laid), fuelX = (core temperature K, kind index, hottest it has been K, mixture
 * diameter m; runoff is the kind's, FUEL_RUNOFF). One invocation per
 * cell; cells without fuel or water return at once. What the fuel is (fuel.ts) sets its
 * surface per volume A = 4 rho_b / (rho_wood d) -- exact for cylinders, Rothermel's sigma for fine
 * fuel -- and from that everything else:
 *   convection with the gas over A (the hottest of this cell and its neighbours: flames lick)
 *   radiation from every flame (radiant clusters), through the cell's optical depth A dx / 4,
 *     shaded by fuel above it; emission through its exposed faces
 *   a ~2 mm heated skin, the rest of a thick piece as a core conducting to it
 *   moisture boiling off first, and slowing pyrolysis while it lasts
 *   pyrolysis ~R_SURF per square metre of hot surface: volatiles into this cell's gas, hot;
 *     burning char keeps the fuel hot
 *   water held up to ~60% of the fuel's mass; the rest drips to the cell below, then the ground
 * The gas side of heat and steam goes through the exchange buffer, which combust applies. */
function fuelSource(grid: Grid): string {
  return `${gridWgsl(grid)}${PARAMS_WGSL}
@group(0) @binding(1) var<storage, read_write> q: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> exchange: array<atomic<i32>>;
@group(0) @binding(3) var<storage, read_write> fuel: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> fuelX: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> wetAdd: array<atomic<i32>>;
// radiating blocks of gas: (centroid m, -), (power W, -)
@group(0) @binding(6) var<storage, read> radiant: array<vec4f>;
@group(0) @binding(7) var<storage, read> radiantCount: array<u32>;
${act(grid, 8)}
// blocks with something interesting this step (for the activity update)
@group(0) @binding(9) var<storage, read_write> raw: array<atomic<u32>>;
@group(0) @binding(10) var<storage, read> flags: array<u32>;
${SOLID_WGSL}
const BED_BOIL = 1000.0;   // W/(m^2 K)
const R_SURF = 0.012;      // kg/(m^2 s) of hot wood surface
const WOOD_RHO = ${WOOD_DENSITY}.0;
const WOOD_CP = ${WOOD_CP}.0;
${FUEL_DIAMETER_WGSL}
fn surfacePerVolume(rb: f32, d: f32) -> f32 {
  if (rb <= 0.0 || d <= 0.0) { return 0.0; }
  return min(4.0 * rb / (WOOD_RHO * d), 2000.0);
}
${linearEntry("CELLS", `  var f = fuel[id];
  // (most cells hold no fuel: return before touching the exchange atomics unless water arrived)
  // (burnt-out cells still hot keep coming here until they have cooled)
  let spent = f.x <= 0.0 && f.z <= 0.0 && (f.w <= 0.0 || f.y <= ambientT() + 5.0);
  if (spent && atomicLoad(&exchange[EX_STRIDE * id + 3u]) == 0) { return; }
  let waterIn = f32(atomicExchange(&exchange[EX_STRIDE * id + 3u], 0)) / EX_WATER;
  if (spent && waterIn <= 0.0) { return; }
  let c = cellCoords(id);
  var fx = fuelX[id];
  let h = dt();
  let Ta = ambientT();
  let dx = P.a.y;
  var s = q[id];
  var rb = f.x;
  var Tf = max(f.y, Ta);
  let kind = u32(fx.y + 0.5);
  let d = fuelDiameter(fx);
  let A = surfacePerVolume(rb, d);
  // water arriving: some of it runs off a pile (to the ground); what stays soaks in, cold
  let shed = FUEL_RUNOFF[min(u32(fx.y + 0.5), ${FUEL_KIND_LIST.length}u)] * smoothstep(0.0, 50.0, rb);
  var w = f.z + waterIn * (1.0 - shed);
  var dripDown = waterIn * shed;
  // what heats with the surface: a ~2 mm skin, or all of it if thinner
  let skin = min(rb, A * WOOD_RHO * min(0.5 * d, 0.002));
  let C = 2000.0 + WOOD_CP * skin;
  Tf = max(Ta, Tf - waterIn * (1.0 - shed) * 4186.0 * max(min(Tf, 373.0) - 300.0, 0.0) / C);
  // the core: the rest of a thick piece, conducting to the skin
  var Tc = max(fx.x, Ta);
  let Ccore = WOOD_CP * max(rb - skin, 0.0);
  if (Ccore > 1.0) {
    let k = 6.0 * A * (Tc - Tf) * h;
    Tf = Tf + k / C;
    Tc = Tc - k / Ccore;
  } else {
    Tc = Tf;
  }
  // convection where the fuel meets open air, with the flame here or next door. Inside solid
  // wood there is no air: wood conducts so poorly (~2e-7 m^2/s) that a log's interior is
  // insulated, and a log burns from its surface inward.
  let open = 1.0 - min(rb / WOOD_RHO, 1.0);
  var Tgas = select(ambientT(), s.x, open > 0.5);
  var exposed = 0.0;
  var airy = 0.0;
  for (var n = 0; n < 6; n = n + 1) {
    var nc = c;
    nc[n / 2] = nc[n / 2] + select(-1, 1, (n & 1) == 1);
    if (!inGrid(nc)) { exposed = exposed + select(1.0, 0.0, nc.y < 0); airy = airy + select(1.0, 0.0, nc.y < 0); continue; }
    if (solidOf(nc) == TERRAIN) { continue; }
    let ni = cellIndex(nc);
    let fnb = fuel[ni].x;
    if (fnb < 0.5 * WOOD_RHO) { Tgas = max(Tgas, q[ni].x); airy = airy + 1.0; }
    if (fnb < 1e-3) { exposed = exposed + 1.0; }
  }
  let rhoCp = airDensity(s.x) * CP_AIR;
  var heatOut = 0.0;
  // solid wood convects through its exposed faces (1/dx per face per volume); porous fuel
  // (grass, twigs, foliage) over all of its surface
  let solidFrac = 1.0 - open;
  let Aconv = mix(A, airy / dx, smoothstep(0.2, 0.6, solidFrac));
  if (A > 0.0) {
    let hxRate = P.g.x * Aconv * h;
    let hx = (Tgas - Tf) * hxRate / (1.0 + hxRate / C + hxRate / rhoCp);
    Tf = Tf + hx / C;
    heatOut = heatOut + hx / rhoCp;
  }
  // radiation: the cell's optical depth through its fuel; what arrives from above is shaded
  // by the fuel over it (a canopy shades the litter under it)
  let tau = 0.25 * A * dx;
  // porous fuel absorbs through its optical depth; solid wood is opaque
  let eps = max(1.0 - exp(-tau), smoothstep(0.2, 0.6, min(rb / WOOD_RHO, 1.0)) * select(0.0, 1.0, airy > 0.0));
  if (eps > 1e-4) {
    var tauAbove = 0.0;
    for (var j = c.y + 1; j < min(c.y + 24, DIMS.y); j = j + 1) {
      let fa = fuel[cellIndex(vec3i(c.x, j, c.z))];
      if (fa.x < 1e-3) { break; }
      tauAbove = tauAbove + 0.25 * surfacePerVolume(fa.x, fuelDiameter(fuelX[cellIndex(vec3i(c.x, j, c.z))])) * dx;
    }
    let p = (vec3f(c) + 0.5) * dx;
    var phi = 0.0;
    let nr = radiantCount[0];
    for (var i = 0u; i < nr; i = i + 1u) {
      let dv = radiant[2u * i].xyz - p;
      let r2 = dot(dv, dv) + 4.0 * dx * dx;
      let fromAbove = max(dv.y, 0.0) / sqrt(r2);
      phi = phi + radiant[2u * i + 1u].x * mix(1.0, exp(-tauAbove), fromAbove) / (12.566 * r2);
    }
    // a cluster is a point source: inside one, 1/r^2 runs away. No fire delivers much more than
    // ~200 kW/m^2 (a large pool fire's flame is ~1300-1500 K, sigma T^4 ~ 150-290 kW/m^2)
    phi = min(phi, 2.5e5);
    let absorbed = 0.9 * eps * phi / dx;
    // each face open to the air radiates eps sigma T^4 over its dx^2 (interior faces see fuel at
    // about their own temperature: little net exchange)
    let emitted = 0.9 * eps * 5.67e-8 * (pow(Tf, 4.0) - pow(Ta, 4.0)) * max(exposed, 0.5) / dx;
    // and radiation can't heat the fuel past the flames it comes from
    let Trad = Tf + (absorbed - emitted) * h / C;
    Tf = select(Trad, min(Trad, max(Tf, 1600.0)), absorbed > emitted);
  }
  // moisture boils off first; held water beyond ~60% of the fuel's mass drips down
  var steam = 0.0;
  var volume = 0.0;
  if (w > 0.0) {
    let boil = min(w, BED_BOIL * max(A, 1.0 / dx) * max(Tf - 373.0, 0.0) * h / LATENT);
    w = w - boil;
    Tf = Tf - boil * LATENT / C;
    steam = boil;
    volume = boil * steamVolume(s.x) / h;
    let cap = 0.6 * rb;
    if (w > cap) {
      let drip = (w - cap) * (1.0 - exp(-5.0 * h));
      w = w - drip;
      dripDown = dripDown + drip;
    }
  }
  if (dripDown > 0.0) {
    let below = c - vec3i(0, 1, 0);
    if (c.y > 0 && !isSolid(below)) {
      atomicAdd(&exchange[EX_STRIDE * cellIndex(below) + 3u], i32(dripDown * EX_WATER));
    } else {
      atomicAdd(&wetAdd[u32(c.x) + NX * u32(c.z)], i32(dripDown * dx * EX_WATER));
    }
  }
  // dry (< ~12%) fuel burns freely; seasoned (15%) at ~60%, green (50%) ~10%, soaked hardly
  let dryness = 1.0 / (1.0 + 25.0 * max(w / max(rb, 1e-3) - 0.12, 0.0));
  if (rb > 0.0) {
    // (the last of it burns at the surface a tenth of the laid fuel would have: a bed burns
    // out in seconds -- a rate falling with what is left (A shrinks with rb) left a tail of a
    // few percent of the fuel feeding flames over the burnt ground for minutes)
    let Aburn = max(A, surfacePerVolume(0.1 * f.w, d));
    let rate = P.h.x * R_SURF * Aburn * dryness * smoothstep(P.h.w, P.h.w + 300.0, Tf);
    let m = min(rb, rate * h);
    rb = rb - m;
    if (m > 0.0) {
      // the volatiles leave through the surface into the air: into this cell where it is mostly
      // air (grass, kindling), else out of the wood into the most open neighbouring cell
      var dest = id;
      if (rb > 0.2 * WOOD_RHO) {
        var least = rb;
        for (var n = 0; n < 6; n = n + 1) {
          var nc = c;
          nc[n / 2] = nc[n / 2] + select(-1, 1, (n & 1) == 1);
          if (!inGrid(nc) || isSolid(nc)) { continue; }
          let fr = fuel[cellIndex(nc)].x;
          if (fr < least) { least = fr; dest = cellIndex(nc); }
        }
      }
      // the volatiles are gas: m kg/m^3 of it takes m / rho_gas of volume, which pushes out of
      // the wood (a volume source) -- without it they piled up in a pile's interior at many
      // times any gas's density
      let gasVol = min(m / airDensity(max(s.x, P.h.w)) / h, 50.0);
      if (dest == id) {
        volume = volume + gasVol;
        s.y = s.y + m * P.h.y;
        s.x = max(s.x, mix(s.x, min(max(Tf, P.h.w + 100.0), 1600.0), 0.5));
      } else {
        atomicAdd(&exchange[EX_STRIDE * dest + 4u], i32(m * P.h.y * EX_FUEL));
        atomicAdd(&exchange[EX_STRIDE * dest + 2u], i32(gasVol * EX_VOLUME));
        // carrying the wood surface's heat (negative heat out = heating that cell's gas)
        let Tdest = q[dest].x;
        let Tvol = min(max(Tf, P.h.w + 100.0), 1600.0);
        if (Tvol > Tdest) { atomicAdd(&exchange[EX_STRIDE * dest], -i32(0.8 * (Tvol - Tdest) * EX_HEAT)); }
      }
      // burning char keeps the fuel hot
      // (glowing char tops out ~1300 K: past that its oxidation is oxygen-starved)
      Tf = Tf + min(m * P.h.z / C, max(1300.0 - Tf, 0.0));
    }
  }
  // a torch put to it (the Ignite tool): fuel within the radius, up to half a metre up
  if (P.i.w > 0.0 && distance(vec2f(c.xz) + 0.5, P.i.yz) < P.i.w && f32(c.y - floorJ(c.x, c.z)) * dx < 0.5 && rb > 0.0) { Tf = max(Tf, 1000.0); Tc = max(Tc, 700.0); }
  // burnt out: the ash left cools to the air over it in a few seconds (fuel with no surface
  // left has nothing else to cool it, and would glow where it went out forever)
  if (rb <= 0.0) { Tf = mix(Tf, max(min(s.x, Tf), Ta), 1.0 - exp(-h / 3.0)); }
  s.w = s.w + steam;
  q[id] = s;
  fuel[id] = vec4f(max(rb, 0.0), Tf, max(w, 0.0), f.w);
  // its history: the hottest it has been (scorched, charred and ashed fuel stays that way)
  fuelX[id] = vec4f(Tc, fx.y, max(fx.z, Tf), fx.w);
  // fuel warmer than the air wakes the gas around it (it will heat it, then burn into it)
  // (pyrolysing fuel is fire: level 2)
  if (Tf > ambientT() + 15.0 || volume > 0.0) { atomicMax(&raw[blockIndex(c)], select(1u, 2u, Tf > P.h.w && rb > 0.0)); }
  if (cellActivity(c) > 0u) {
    atomicAdd(&exchange[EX_STRIDE * id], i32(clamp(heatOut, -5000.0, 5000.0) * EX_HEAT));
    atomicAdd(&exchange[EX_STRIDE * id + 2u], i32(min(volume, 50.0) * EX_VOLUME));
  }`)}`;
}

/** The bare ground, per column: puddles (water kg/m^2) and the soil's temperature. Water landing
 * soaks into the lowest fuel; the rest pools, boils off hot soil, soaks away slowly. */
function soilSource(grid: Grid): string {
  return `${gridWgsl(grid)}${PARAMS_WGSL}
@group(0) @binding(1) var<storage, read> q: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> exchange: array<atomic<i32>>;
@group(0) @binding(3) var<storage, read_write> soil: array<vec2f>;
@group(0) @binding(4) var<storage, read_write> wetAdd: array<atomic<i32>>;
@group(0) @binding(5) var<storage, read> fuel: array<vec4f>;
${act(grid, 6)}
@group(0) @binding(7) var<storage, read> floorH: array<f32>;
${FLOOR_WGSL}
${linearEntry("NX * NZ", `  let x0 = i32(id % NX);
  let z0 = i32(id / NX);
  let c = vec3i(x0, floorCell(x0, z0), z0);
  let cell = cellIndex(c);
  let s = q[cell];
  let h = dt();
  let Ta = ambientT();
  let dx = P.a.y;
  var sw = soil[id];
  var w = sw.x + f32(atomicExchange(&wetAdd[id], 0)) / EX_WATER;
  // the soil's top ~1 cm (~30 kJ/m^2K) follows the gas over it
  var Ts = max(sw.y, Ta);
  let rhoCp = airDensity(s.x) * CP_AIR;
  let hx = 10.0 * (s.x - Ts) * h;
  Ts = Ts + hx / 30000.0;
  var heatOut = hx / (rhoCp * dx);
  var steam = 0.0;
  var volume = 0.0;
  if (w > 0.0) {
    // water soaks up into the fuel lying on it (the bottom cell), up to what that fuel holds
    let fb = fuel[cell];
    if (fb.x > 0.0) {
      let room = max(0.6 * fb.x - fb.z, 0.0) * dx;
      let up = min(w, room) * (1.0 - exp(-2.0 * h));
      w = w - up;
      atomicAdd(&exchange[EX_STRIDE * cell + 3u], i32(up / dx * EX_WATER));
    }
    // hot gas over a puddle boils it; it soaks away slowly
    let boil = min(w, 30.0 * max(s.x - 373.0, 0.0) * h / LATENT);
    w = w - boil;
    heatOut = heatOut + boil * LATENT / (rhoCp * dx);
    steam = boil / dx;
    volume = boil * steamVolume(s.x) / (dx * h);
    w = w * exp(-P.g.z * h);
  }
  soil[id] = vec2f(max(w, 0.0), Ts);
  if (cellActivity(c) > 0u) {
    atomicAdd(&exchange[EX_STRIDE * cell], i32(clamp(heatOut, -5000.0, 5000.0) * EX_HEAT));
    atomicAdd(&exchange[EX_STRIDE * cell + 1u], i32(steam * EX_STEAM));
    atomicAdd(&exchange[EX_STRIDE * cell + 2u], i32(min(volume, 50.0) * EX_VOLUME));
  }`)}`;
}

/** The fuel summed down each column, for everything that thinks in columns (the renderer's
 * ground, grass and logs, sparks, the soaking check, the scripts):
 *   ground = (water kg/m^2, hottest fuel T, fuel load kg/m^2, load when laid kg/m^2)
 *   core   = (hottest core T, runoff, fuel top height m, kind of the most fuel) */
function columnsSource(grid: Grid): string {
  return `${gridWgsl(grid)}${PARAMS_WGSL}
@group(0) @binding(1) var<storage, read> fuel: array<vec4f>;
@group(0) @binding(2) var<storage, read> fuelX: array<vec4f>;
@group(0) @binding(3) var<storage, read> soil: array<vec2f>;
@group(0) @binding(4) var<storage, read_write> ground: array<vec4f>;
${FUEL_DIAMETER_WGSL}
@group(0) @binding(5) var<storage, read_write> core: array<vec4f>;
@group(0) @binding(6) var<storage, read> floorH: array<f32>;
${FLOOR_WGSL}
${linearEntry("NX * NZ", `  let x = i32(id % NX);
  let z = i32(id / NX);
  let dx = P.a.y;
  let sw = soil[id];
  var water = sw.x;
  var T = sw.y;
  var load = 0.0;
  var laid = 0.0;
  var Tc = ambientT();
  var top = 0.0;
  var kind = 0.0;
  var most = 0.0;
  var runoff = 0.0;
  for (var j = 0; j < i32(NY); j = j + 1) {
    let i = cellIndex(vec3i(x, j, z));
    let f = fuel[i];
    if (f.w <= 0.0) { continue; }
    let fx = fuelX[i];
    load = load + f.x * dx;
    laid = laid + f.w * dx;
    water = water + f.z * dx;
    if (f.x > 0.0) { T = max(T, f.y); Tc = max(Tc, fx.x); top = max((f32(j) + 1.0) * dx - floorAt(x, z), dx); }
    if (f.w > most) { most = f.w; kind = fx.y; runoff = FUEL_RUNOFF[min(u32(fx.y + 0.5), ${FUEL_KIND_LIST.length}u)]; }
  }
  ground[id] = vec4f(water, T, load, laid);
  core[id] = vec4f(Tc, runoff, top, kind);`)}`;
}

/** Radiating gas summed into blocks (power-weighted centroid, total W), appended to a list. */
function radiantSource(grid: Grid, block: number): string {
  // one workgroup per block: 64 threads stride over its cells, then sum in shared memory
  return `${gridWgsl(grid)}${PARAMS_WGSL}
@group(0) @binding(1) var<storage, read> reaction: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> radiant: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> radiantCount: array<atomic<u32>>;
var<workgroup> sw: array<vec4f, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  var acc = vec4f(0.0); // centroid * power (xyz), power
  for (var t = li; t < ${block ** 3}u; t = t + 64u) {
    let c = vec3i(wid * ${block}u + vec3u(t % ${block}u, (t / ${block}u) % ${block}u, t / ${block * block}u));
    if (!inGrid(c)) { continue; }
    let w = reaction[cellIndex(c)].y;
    if (w <= 0.0) { continue; }
    acc = acc + vec4f(w * (vec3f(c) + 0.5), w);
  }
  sw[li] = acc;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (li < s) { sw[li] = sw[li] + sw[li + s]; }
    workgroupBarrier();
  }
  if (li != 0u || sw[0].w < 1e-3) { return; }
  let dx = P.a.y;
  let slot = atomicAdd(&radiantCount[0], 1u);
  radiant[2u * slot] = vec4f(sw[0].xyz / sw[0].w * dx, 0.0);
  radiant[2u * slot + 1u] = vec4f(sw[0].w * dx * dx * dx, 0.0, 0.0, 0.0);
}`;
}

const MAX_DEPOSITS = 32;

/** The front's gate (FireSolverOptions.frontGate): the host's ground fuel in this window burns where the
 * ground fire (stack/surface.ts front, fire/front.ts) is burning -- lit there -- and is held below ignition
 * where it hasn't arrived; where it has passed, what burns burns on. G.off: the window's corner in surface
 * texels (mod the map, xz), the ground fuel's kind. */
function gateSource(grid: Grid): string {
  return `${gridWgsl(grid)}
struct Gate { off: vec4f }
@group(0) @binding(0) var<uniform> G: Gate;
@group(0) @binding(1) var<storage, read_write> fuel: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> fuelX: array<vec4f>;
@group(0) @binding(3) var<storage, read> front: array<vec4f>;
const SURF_TEXELS = ${SURFACE_TEXELS};
${linearEntry("CELLS", `  var f = fuel[id];
  if (f.x <= 0.0) { return; }
  var fx = fuelX[id];
  if (abs(fx.y - G.off.z) > 0.5) { return; }
  let c = cellCoords(id);
  let t = vec2i(floor((vec2f(c.xz) + 0.5) * G.off.w / ${SURFACE_CELL} + G.off.xy));
  let w2 = ((t % SURF_TEXELS) + SURF_TEXELS) % SURF_TEXELS;
  let fr = front[u32(w2.x + SURF_TEXELS * w2.y)];
  let fw = fr.w;
  // (ground the front hasn't baked yet is the window's own to burn; where it found no fuel, -1, this fuel waits for it)
  if (fr.x == 0.0) { return; }
  if (fw > 0.0) {
    if (f.y >= 750.0) { return; }
    f.y = 800.0;
    fx.x = max(fx.x, 800.0);
  } else if (fw == 0.0) {
    if (f.y <= 450.0) { return; }
    f.y = 450.0;
    fx.x = min(fx.x, 450.0);
  } else { return; }
  fuel[id] = f;
  fuelX[id] = fx;`)}`;
}

const CLEAR_COUNT_WGSL = `@group(0) @binding(0) var<storage, read_write> radiantCount: array<u32>;
@compute @workgroup_size(1)
fn main() { radiantCount[0] = 0u; }`;

/** Fuel arriving (FuelDeposit), up to MAX_DEPOSITS per step, one invocation per cell: sticks
 * rasterised as the wood they are (thinner than a cell: their mass spread over the cells they
 * pass through), beds as their bulk density. */
function depositSource(grid: Grid): string {
  return `${gridWgsl(grid)}
// a: centre xyz, kind | b: axis xyz, half length | c: radius, bed density, moisture, ignite T
// d: shape (0 stick, 1 box, 2 disc), half extent x, half extent z, bed height | e: patchiness, runoff, -, -
struct Deposit { a: vec4f, b: vec4f, c: vec4f, d: vec4f, e: vec4f }
struct Deposits { count: vec4f, list: array<Deposit, ${MAX_DEPOSITS}> } // count, dx
@group(0) @binding(0) var<uniform> D: Deposits;
@group(0) @binding(1) var<storage, read_write> fuel: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> fuelX: array<vec4f>;
@group(0) @binding(3) var<storage, read> floorH: array<f32>;
@group(0) @binding(4) var<storage, read> fuelMap: array<f32>;
// the world's surface map (burnt, charred, wet, visited per texel); D.count.z: the window's corner in
// texels (mod the map), < 0 without a map
@group(0) @binding(5) var<storage, read> surface: array<vec4f>;
// ... and its front (the ground fire beyond the windows: w > 0 burning there)
@group(0) @binding(6) var<storage, read> front: array<vec4f>;
const SURF_TEXELS = ${SURFACE_TEXELS};
fn surfIndex(xz: vec2f) -> u32 {
  let t = vec2i(floor(xz / ${SURFACE_CELL} + D.count.zw));
  let w = ((t % SURF_TEXELS) + SURF_TEXELS) % SURF_TEXELS;
  return u32(w.x + SURF_TEXELS * w.y);
}
fn burntAt(xz: vec2f) -> f32 {
  if (D.count.z < 0.0) { return 0.0; }
  let m = surface[surfIndex(xz)];
  return select(0.0, m.x, m.w > 0.0);
}
// ground the front is burning: fuel laid there arrives alight (a window moving onto the front)
fn frontBurning(xz: vec2f) -> bool { return D.count.z >= 0.0 && front[surfIndex(xz)].w > 0.0; }
fn floorAt(x: i32, z: i32) -> f32 { return floorH[u32(clamp(x, 0, i32(NX) - 1)) + NX * u32(clamp(z, 0, i32(NZ) - 1))]; }
const WOOD_RHO = ${WOOD_DENSITY}.0;
${FUEL_DIAMETER_WGSL}
fn phash(p: vec2f) -> f32 { return fract(sin(dot(floor(p), vec2f(12.9898, 78.233))) * 43758.5453); }
${linearEntry("CELLS", `  let dx = D.count.y;
  let c = cellCoords(id);
  let p = (vec3f(c) + 0.5) * dx;
  var f = fuel[id];
  var fx = fuelX[id];
  var changed = false;
  var alight = false;
  for (var i = 0u; i < u32(D.count.x); i = i + 1u) {
    let e = D.list[i];
    var added = 0.0;
    if (e.d.x < 0.5) {
      // a stick: a cylinder of wood along its axis
      let rel = p - e.a.xyz;
      let along = clamp(dot(rel, e.b.xyz), -e.b.w, e.b.w);
      let dist = length(rel - e.b.xyz * along);
      let r = e.c.x;
      if (dist > r + 0.5 * dx) { continue; }
      if (r >= 0.5 * dx) {
        added = WOOD_RHO * clamp((r + 0.5 * dx - dist) / dx, 0.0, 1.0);
      } else {
        // thinner than a cell: its wood spread over the cells along it
        added = WOOD_RHO * 3.14159 * r * r / (dx * dx) * clamp(1.0 - dist / (0.5 * dx + r), 0.0, 1.0);
      }
    } else if (e.d.x > 2.5) {
      // the host's ground fuel: a bed everywhere, its load per column from the map
      let base = floorAt(c.x, c.z);
      if (p.y < base || p.y - base > e.d.w) { continue; }
      let load = fuelMap[u32(c.x) + NX * u32(c.z)] * (1.0 - burntAt(p.xz));
      if (load <= 0.0) { continue; }
      added = load * e.c.y * (1.0 - e.e.x * phash(p.xz / 0.12));
      alight = alight || frontBurning(p.xz);
    } else {
      // a bed: bulk fuel from the ground up to its height, over a box or a disc -- on the
      // terrain (a bed laid above the ground at its centre stays that far above it)
      let lp = p.xz - e.a.xz;
      let inside = select(length(lp) <= e.d.y, all(abs(lp) <= e.d.yz), e.d.x < 1.5);
      let mid = vec2i(floor(e.a.xz / dx));
      let base = floorAt(c.x, c.z) + max(e.a.y - floorAt(mid.x, mid.y), 0.0);
      if (!inside || p.y - base > e.d.w || p.y < base) { continue; }
      let uneven = 1.0 - e.e.x * phash(p.xz / 0.12);
      added = e.c.y * uneven * (1.0 - burntAt(p.xz));
    }
    if (added <= 0.0) { continue; }
    // the mixture's surface-weighted diameter, then the kind (by what dominates the mass)
    let dNew = FUEL_DIAMETER[min(u32(e.a.w + 0.5), ${FUEL_KIND_LIST.length}u)];
    fx.w = (f.x + added) / (select(0.0, f.x / fuelDiameter(fx), f.x > 0.0) + added / dNew);
    if (added > f.x) { fx.y = e.a.w; }
    if (e.c.w > 0.0) { fx.z = max(fx.z, e.c.w); }
    f.x = f.x + added;
    f.w = f.w + added;
    f.z = f.z + added * e.c.z;
    if (e.c.w > 0.0) { f.y = max(f.y, e.c.w); fx.x = max(fx.x, e.c.w); }
    changed = true;
  }
  if (alight) { f.y = max(f.y, 900.0); fx.x = max(fx.x, 900.0); fx.z = max(fx.z, 900.0); }
  if (changed) {
    fuel[id] = f;
    fuelX[id] = fx;
  }`)}`;
}

/** A whole field of fuel arriving at once (FuelField: a tree, rasterised on the CPU), merged into
 * the cells like a deposit: add = (dry mass kg/m^3, water kg/m^3, sum m/d, kind of most mass). */
function fieldSource(grid: Grid): string {
  return `${gridWgsl(grid)}
@group(0) @binding(0) var<storage, read> add: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> fuel: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> fuelX: array<vec4f>;
${FUEL_DIAMETER_WGSL}
${linearEntry("CELLS", `  let a = add[id];
  if (a.x <= 0.0) { return; }
  var f = fuel[id];
  var fx = fuelX[id];
  fx.w = (f.x + a.x) / (select(0.0, f.x / fuelDiameter(fx), f.x > 0.0) + a.z);
  if (a.x > f.x) { fx.y = a.w; }
  f.x = f.x + a.x;
  f.w = f.w + a.x;
  f.z = f.z + a.y;
  fuel[id] = f;
  fuelX[id] = fx;`)}`;
}

/** Standing water spreads over the ground (a thin film, linear diffusion), as fluxes between
 * neighbouring columns through wetAdd. One invocation per column. */
function spreadSource(grid: Grid): string {
  return `${gridWgsl(grid)}${PARAMS_WGSL}
@group(0) @binding(1) var<storage, read> soil: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> wetAdd: array<atomic<i32>>;
@group(0) @binding(3) var<storage, read> floorH: array<f32>;
${FLOOR_WGSL}
${linearEntry("NX * NZ", `  let x = i32(id % NX);
  let z = i32(id / NX);
  let w = soil[id].x;
  let level = w + 1000.0 * floorAt(x, z);
  if (w <= 1e-5) { return; }
  // explicit diffusion, stable for D dt / dx^2 <= 1/8 per neighbour
  let rate = min(0.004 * dt() / (P.a.y * P.a.y), 0.12);
  var out = 0.0;
  for (var n = 0; n < 4; n = n + 1) {
    let o = array<vec2i, 4>(vec2i(1, 0), vec2i(-1, 0), vec2i(0, 1), vec2i(0, -1))[n];
    let nx = x + o.x;
    let nz = z + o.y;
    if (nx < 0 || nz < 0 || nx >= i32(NX) || nz >= i32(NZ)) { continue; }
    let flow = min(rate * max(level - soil[u32(nx) + NX * u32(nz)].x - 1000.0 * floorAt(nx, nz), 0.0), 0.25 * w);
    out = out + flow;
    atomicAdd(&wetAdd[u32(nx) + NX * u32(nz)], i32(flow * EX_WATER));
  }
  atomicAdd(&wetAdd[id], -i32(out * EX_WATER));`)}`;
}

/** Radiant blocks: about 12 across the box's width. */
export function radiantBlock(grid: Grid): number {
  return Math.max(2, Math.ceil(grid.dims[0] / 12));
}

/** Solids and the pressure solve's unknowns, per cell (every cell, every step): bits 8-15 the
 * solid there (scene object index + 1, 255 the ball, 0 none), bit 0 set where the cell is gas
 * the solve has to find a pressure for (not solid, in an active block). */
function solidsSource(grid: Grid): string {
  return `${gridWgsl(grid)}${PARAMS_WGSL}
@group(0) @binding(1) var<storage, read_write> flags: array<u32>;
${act(grid, 2)}
${objectsWgsl(3, 4)}
@group(0) @binding(5) var<storage, read> floorH: array<f32>;
${FLOOR_WGSL}
${linearEntry("CELLS", `  let c = cellCoords(id);
  var k = 0u;
  if (P.obstacle.w > 0.0 && distance(vec3f(c) + 0.5, P.obstacle.xyz) < P.obstacle.w) { k = 255u; }
  let pw = (vec3f(c) + 0.5) * P.a.y;
  for (var i = 0u; i < objCount() && k == 0u; i = i + 1u) {
    if (objMode(i) == 2u || !objNear(i, pw, P.a.y)) { continue; }
    if (objDist(i, pw) < 0.0) { k = i + 1u; }
  }
  // the terrain (254) under everything else
  let fj = floorCell(c.x, c.z);
  if (k == 0u && c.y < fj) { k = 254u; }
  flags[id] = select(0u, 1u, k == 0u && cellActivity(c) >= 2u) | (k << 8u) | (u32(max(fj, 0)) << 16u);`)}`;
}

/** A wood object's interior as fuel (FuelField layout, then merged by the field kernel): solid
 * wood where the cell is inside, partial at the surface. */
function objectWoodSource(grid: Grid): string {
  return `${gridWgsl(grid)}${PARAMS_WGSL}
@group(0) @binding(1) var<storage, read_write> add: array<vec4f>;
${objectsWgsl(2, 3)}
${linearEntry("CELLS", `  let c = cellCoords(id);
  let pw = (vec3f(c) + 0.5) * P.a.y;
  var a = vec4f(0.0);
  // the wood objects to lay this step (_p.y set for one step), _p.x their moisture
  for (var i = 0u; i < objCount(); i = i + 1u) {
    if (objMode(i) != 2u || O.list[i]._p.y < 0.5 || !objNear(i, pw, P.a.y)) { continue; }
    let cover = clamp(0.5 - objDist(i, pw) / P.a.y, 0.0, 1.0);
    if (cover > 0.0) {
      let rb = ${WOOD_DENSITY}.0 * cover;
      a = a + vec4f(rb, rb * O.list[i]._p.x, rb / ${FUEL_KINDS.logs.diameter}, 0.0);
      a.w = ${FUEL_KINDS.logs.index}.0;
    }
  }
  add[id] = a;`)}`;
}

/** Activity, part 1 (per cell, active blocks only): anything that isn't still ambient air
 * marks its block, and the block it is heading for (velocity x a few steps: a fast plume
 * crosses a block in one or two). */
function markSource(grid: Grid): string {
  return `${gridWgsl(grid)}${PARAMS_WGSL}
@group(0) @binding(1) var<storage, read> q: array<vec4f>;
@group(0) @binding(2) var<storage, read> q2: array<vec4f>;
@group(0) @binding(3) var<storage, read> vel: array<f32>;
${act(grid, 4)}
@group(0) @binding(5) var<storage, read_write> raw: array<atomic<u32>>;
${linearEntry("CELLS", `  let c = cellCoords(id);
  if (cellActivity(c) < 2u) { return; }
  let s = q[id];
  let u = 0.5 * vec3f(
    vel[faceIndex(0u, c)] + vel[faceIndex(0u, c + vec3i(1, 0, 0))],
    vel[faceIndex(1u, c)] + vel[faceIndex(1u, c + vec3i(0, 1, 0))],
    vel[faceIndex(2u, c)] + vel[faceIndex(2u, c + vec3i(0, 0, 1))]);
  // what the fire has made (heat, gases, smoke, steam, used air) -- not motion: the flow a fire
  // drives reaches far past its smoke, and activating on it cascades over the whole box (the
  // open boundary moves out, the flow follows it). Sparse Pyro solvers activate the same way.
  // thresholds at what could be seen or matter: smoke at 2e-3 is < 1% opacity over a metre;
  // steam at 1e-3 kg/m^3 is a tenth of the air's own humidity; fuel gas at 1e-3 can't burn
  let busy = s.x > ambientT() + 5.0 || s.y > 1e-3 || s.z > 2e-3 || s.w > 1e-3 || q2[id].x < 0.99;
  if (!busy) { return; }
  // level 2: fire (flame-hot gas, ~800 K and up) -- what a window must never drop;
  // level 1: what the fire has left (smoke, steam, used air, the hot plume above the flames:
  // at +300 K it filled a campfire's whole box and the window grew to hold it)
  let level = select(1u, 2u, s.x > ambientT() + 500.0);
  atomicMax(&raw[blockIndex(c)], level);
  let ahead = c + vec3i(round(u * dt() * P.a.z * 6.0));
  if (inGrid(ahead)) { atomicMax(&raw[blockIndex(ahead)], level); }`)}`;
}

/** Activity, part 2 (per block): active if it or a neighbour was marked, or an emitter, the
 * obstacle or the ignite tool reaches it; otherwise counting down (through 1, the settling
 * step) to 0. Counts active blocks into count[0]. */
function dilateSource(grid: Grid): string {
  const [bx, by, bz] = activityDims(grid);
  return `${gridWgsl(grid)}${PARAMS_WGSL}
@group(0) @binding(1) var<storage, read_write> actv: array<u32>;
@group(0) @binding(2) var<storage, read> raw: array<u32>;
@group(0) @binding(3) var<storage, read_write> count: array<atomic<u32>>;
${objectsWgsl(4, null)}
// per block: fire in or next to it (raw level 2), for the window (window.ts)
@group(0) @binding(5) var<storage, read_write> hot: array<u32>;
const BD = vec3i(${bx}, ${by}, ${bz});
const BS = 8.0;
fn boxDist(lo: vec3f, hi: vec3f, p: vec3f) -> f32 { return length(max(max(lo - p, p - hi), vec3f(0.0))); }
${linearEntry(`${bx * by * bz}u`, `  let b = vec3i(i32(id) % BD.x, (i32(id) / BD.x) % BD.y, i32(id) / (BD.x * BD.y));
  var on = false;
  var fire = 0u;
  for (var n = 0; n < 27; n = n + 1) {
    let nb = b + vec3i(n % 3 - 1, (n / 3) % 3 - 1, n / 9 - 1);
    if (any(nb < vec3i(0)) || any(nb >= BD)) { continue; }
    let r = raw[u32(nb.x + BD.x * (nb.y + BD.y * nb.z))];
    if (r != 0u) { on = true; }
    if (r >= 2u) { fire = 1u; }
  }
  hot[id] = fire;
  // the block's cells, in cell units
  let lo = vec3f(b) * BS;
  let hi = lo + BS;
  let ne = u32(P.obstacleVel.w);
  for (var i = 0u; i < ne && !on; i = i + 1u) {
    let e = P.emitters[i];
    let ext = select(vec3f(e.posR.w), e.ext.xyz, e.misc.y > 0.5);
    if (boxDist(lo, hi, e.posR.xyz) < length(ext) + BS) { on = true; }
  }
  if (P.obstacle.w > 0.0 && boxDist(lo, hi, P.obstacle.xyz) < P.obstacle.w + BS) { on = true; }
  for (var i = 0u; i < objCount() && !on; i = i + 1u) {
    let o = O.list[i];
    let moving = length(o.vel.xyz) + length(o.ang.xyz) * o.r2.w > 0.01;
    if ((objMode(i) == 1u || moving) && boxDist(lo, hi, o.a.xyz / P.a.y) < o.r2.w / P.a.y + BS) { on = true; }
  }
  if (P.i.w > 0.0 && boxDist(lo, hi, vec3f(P.i.y, 0.0, P.i.z)) < P.i.w + BS) { on = true; }
  let prev = actv[id];
  let next = select(select(0u, prev - 1u, prev > 0u), ${ACTIVE_HOLD}u, on);
  actv[id] = next;
  if (next >= 2u) { atomicAdd(&count[0], 1u); }`)}`;
}

function clearRawSource(grid: Grid): string {
  return `@group(0) @binding(0) var<storage, read_write> raw: array<u32>;
@group(0) @binding(1) var<storage, read_write> count: array<u32>;
${linearEntry(`${activityBlocks(grid)}u`, `  raw[id] = 0u;
  if (id == 0u) { count[1] = count[0]; count[0] = 0u; }`)}`;
}

export function fireSources(grid: Grid): Record<"emit" | "curl" | "force" | "faces" | "divergence" | "project" | "combust" | "spread" | "fuel" | "soil" | "columns" | "radiant" | "deposit" | "field" | "clearCount", string> {
  return {
    radiant: radiantSource(grid, radiantBlock(grid)),
    deposit: depositSource(grid),
    field: fieldSource(grid),
    clearCount: CLEAR_COUNT_WGSL,
    fuel: fuelSource(grid),
    soil: soilSource(grid),
    columns: columnsSource(grid),
    spread: spreadSource(grid),
    emit: emitSource(grid),
    curl: curlSource(grid),
    force: forceSource(grid),
    faces: faceSource(grid),
    divergence: divergenceSource(grid),
    project: projectSource(grid),
    combust: combustSource(grid),
  };
}

export interface FireSolverOptions {
  dims: [number, number, number];
  /** Height of the box (m); dx = height / ny. */
  height: number;
  pressureIterations?: number;
  /** Relative r.z the pressure solve stops at (residual ~ sqrt of it). 1e-3 by default: the bonfire's plume velocity and flame height are unchanged from 1e-6 (docs/fire-physics-validation.md) at ~20% less step time. */
  pressureTolerance?: number;
  /** webgpu-compute-kit's GridPoissonOptions.smoother (default: the kit's). For A/B runs. */
  pressureSmoother?: "jacobi" | "rbgs";
  /** Simulate only the blocks where something is happening (default true): quiet blocks are
   * still ambient air, an open boundary for the pressure solve, and cost nothing. */
  sparse?: boolean;
  /** The window's corner in the world (m; y is the height of its floor, the ground). Default the origin. */
  origin?: [number, number, number];
  /** The terrain's height at a world point (m), if the ground isn't flat at origin y: cells under
   * it are solid, and beds, puddles and the soil lie on it. Sampled once per column when the
   * window is made (the window's floor, origin y, should be at or under its lowest point). */
  ground?: (x: number, z: number) => number;
  /** A host's own ground fuel (its grass) as a bed under the whole window: the load (kg/m^2) at a
   * world point, sampled once per column when the window is made, of `kind` (default grass) to the
   * kind's height. */
  groundFuel?: { load: (x: number, z: number) => number; kind?: FuelKindName; height?: number };
  /** The ground fuel burns only where the surface map's ground fire (its front, fire/front.ts) is burning
   * (lit there, held below ignition where it hasn't arrived): a coarse window that would otherwise spread
   * its grass fire faster than a fine one (heat crossing a 26 cm cell at once) follows the calibrated
   * front instead -- refinement's coarse level (world.ts). Needs `surface` with its front. */
  frontGate?: boolean;
  /** The world's surface map (stack/surface.ts; FireSim passes its own): beds aren't laid again
   * on ground it remembers burnt -- a fire lit where one has been finds the ashes. */
  surface?: { buffer: GPUBuffer; front?: GPUBuffer; cell: number; texels: number };
}

export class FireSolver {
  readonly grid: Grid;
  /** FireSolverOptions.ground, and what it gave per column (m above the window's floor). */
  readonly ground: ((x: number, z: number) => number) | null;
  readonly floorHeights: Float32Array<ArrayBuffer>;
  /** FireSolverOptions.groundFuel (window moves carry it over). */
  readonly groundFuel: FireSolverOptions["groundFuel"] | null;
  private readonly surface: FireSolverOptions["surface"] | null;
  readonly params: FireParams = structuredClone(DEFAULT_PARAMS);
  readonly emitters: Emitter[] = [];
  obstacle: Obstacle | null = null;
  /** Simulated seconds. */
  time = 0;
  readonly buffers: {
    velocity: GPUBuffer;
    q: GPUBuffer;
    expansion: GPUBuffer;
    flags: GPUBuffer;
    beta: GPUBuffer;
    rhs: GPUBuffer;
    pressure: GPUBuffer;
    /** Per cell: burn rate (fuel/s), radiated power (W/m^3). */
    reaction: GPUBuffer;
    /** Per cell EXCHANGE_CHANNELS x atomic i32: heat out, steam in, volume source, water in, fuel gas in (see EX_*). */
    exchange: GPUBuffer;
    /** Per ground column: standing water (kg/m^2), bed temperature (K), fuel load (kg/m^2),
     * bed heat capacity (J/m^2K). */
    ground: GPUBuffer;
    /** Atomic additions of water to the ground (see EX_WATER). */
    wetAdd: GPUBuffer;
    /** Solid fuel per cell: (rho_b kg/m^3, T K, water kg/m^3, rho_b when laid) and (core T,
     * kind, hottest T reached, mixture diameter). `ground` / `core` are their per-column summary (columnsSource). */
    fuel: GPUBuffer;
    fuelX: GPUBuffer;
    /** Bare ground per column: puddle water (kg/m^2), soil temperature. */
    soil: GPUBuffer;
    /** The terrain per column: its height above the window's floor (m; FireSolverOptions.ground). */
    floor: GPUBuffer;
    /** The host's ground fuel per column (kg/m^2; FireSolverOptions.groundFuel), laid by "map" deposits. */
    fuelMap: GPUBuffer;
    /** Per column: the fuel's core temperature (K), runoff fraction, pile height (m), fuel kind. */
    core: GPUBuffer;
    /** Radiating blocks of gas (centroid, power) and their count, for the fuel's radiant heating. */
    radiant: GPUBuffer;
    radiantCount: GPUBuffer;
    /** Per cell: oxygen (1 = ambient air's), and spare channels. */
    q2: GPUBuffer;
    /** Per cell: Smagorinsky eddy viscosity (m^2/s). */
    nut: GPUBuffer;
    /** Per 8^3 block: activity count (core activity.ts), and this step's marks. */
    active: GPUBuffer;
    activeRaw: GPUBuffer;
    /** Per block: 1 where there is fire in or next to it (activity marks of level 2). */
    activeHot: GPUBuffer;
    /** [0] active blocks being counted, [1] last step's count. */
    activeCount: GPUBuffer;
  };
  /** Whether quiet blocks are skipped (FireSolverOptions.sparse). */
  readonly sparse: boolean;
  /** Where the grid's corner is in the world (m): the box is a window, origin .. origin + size
   * (y always from the ground). Everything the solver is given is in world metres; the GPU
   * works in the window's own (window-local) coordinates. */
  readonly origin: [number, number, number];
  /** The window in the world (m). */
  get bounds(): { lo: [number, number, number]; hi: [number, number, number] } {
    const s = this.grid.size, o = this.origin;
    return { lo: [o[0], o[1], o[2]], hi: [o[0] + s[0], o[1] + s[1], o[2] + s[2]] };
  }
  /** Fraction of blocks active at the last readStats(). */
  activeFraction = 1;
  private readonly kActivity: { mark: BoundKernel; dilate: BoundKernel; clear: BoundKernel } | null;
  /** Meshes in the fire (objects.ts): colliders, burning surfaces, wood. Add with addObject. */
  objects: SceneObject[] = [];
  /** The scene's own objects: reset() restores them (and lays wood objects' fuel again). */
  sceneObjects: SceneObject[] = [];
  private readonly objUniform: GPUBuffer;
  private readonly objSdf: GPUBuffer;
  private readonly objectData = new Float32Array(4 + MAX_OBJECTS * OBJECT_FLOATS);
  private readonly sdfCache = new Map<Mesh, MeshSdf>();
  private atlasKey = "";
  private readonly atlasOffsets = new Map<MeshSdf, number>();
  private readonly prevPose = new Map<SceneObject, { position: [number, number, number]; rotation: [number, number, number] }>();
  private readonly woodPending = new Set<SceneObject>();
  private readonly kObjects: { solids: BoundKernel };
  /** Lays wood objects' interiors into the field buffer: made with it, on first use (woodKernel). */
  private kWood: BoundKernel | null = null;
  /** The front's gate (FireSolverOptions.frontGate) and its uniform. */
  private kGate: BoundKernel | null = null;
  private gateUniform: GPUBuffer | null = null;
  /** The front's gate is on. */
  get gated(): boolean { return this.kGate !== null; }
  readonly pressure: GridPoissonSolver;
  private readonly pipelines: PipelineCache;
  private readonly advector: Advector;
  readonly uniform: GPUBuffer;
  private readonly paramData = new Float32Array(PARAMS_FLOATS);
  private readonly k: Record<"emit" | "curl" | "force" | "faces" | "divergence" | "project" | "combust" | "spread" | "fuel" | "soil" | "columns" | "radiant" | "deposit" | "clearCount", BoundKernel>;
  private fieldBuffer: GPUBuffer | null = null;
  private fieldKernel: BoundKernel | null = null;
  private pendingFields: Float32Array<ArrayBuffer>[] = [];
  private readonly depositUniform: GPUBuffer;
  /** Fuel waiting to land (addFuel), applied MAX_DEPOSITS per step. */
  private pendingDeposits: FuelDeposit[] = [];
  /** The visible pieces of fuel (logs, sticks), for the renderer. */
  readonly pieces: FuelPiece[] = [];
  private readonly oxygenAdvector: Advector;
  private readonly statsBuffer: GPUBuffer;
  private statsPending = false;
  /** CG iterations the last read-back solve took. */
  lastIterations = 0;
  /** Upper bound for the adaptive per-solve iteration count. */
  readonly maxPressureIterations: number;

  constructor(
    readonly device: GPUDevice,
    options: FireSolverOptions,
    pipelines = new PipelineCache(device, sharedKitPipelines(device)),
  ) {
    const [nx, ny, nz] = options.dims;
    this.grid = new Grid([nx, ny, nz], options.height / ny);
    const g = this.grid;
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const make = (bytes: number, label: string) => device.createBuffer({ size: Math.max(16, bytes), usage, label });
    this.buffers = {
      velocity: make(g.faces * 4, "fire velocity"),
      q: make(g.cells * 16, "fire q"),
      expansion: make(g.cells * 4, "fire expansion"),
      flags: make(g.cells * 4, "fire flags"),
      beta: make(g.faces * 4, "fire beta"),
      rhs: make(g.cells * 4, "fire rhs"),
      pressure: make(g.cells * 4, "fire pressure"),
      reaction: make(g.cells * 8, "fire reaction + radiant power"),
      exchange: make(g.cells * 4 * EXCHANGE_CHANNELS, "fire exchange"),
      ground: make(nx * nz * 16, "fire ground"),
      wetAdd: make(nx * nz * 4, "fire ground water in"),
      fuel: make(g.cells * 16, "fire fuel"),
      fuelX: make(g.cells * 16, "fire fuel x"),
      soil: make(nx * nz * 8, "fire soil"),
      floor: make(nx * nz * 4, "fire terrain"),
      fuelMap: make(nx * nz * 4, "fire ground fuel map"),
      core: make(nx * nz * 16, "fire bed core"),
      radiant: make(Math.ceil(nx / radiantBlock(this.grid)) * Math.ceil(ny / radiantBlock(this.grid)) * Math.ceil(nz / radiantBlock(this.grid)) * 32, "fire radiant blocks"),
      radiantCount: make(16, "fire radiant count"),
      q2: make(g.cells * 16, "fire oxygen"),
      nut: make(g.cells * 4, "fire eddy viscosity"),
      active: make(activityBlocks(g) * 4, "fire activity"),
      activeRaw: make(activityBlocks(g) * 4, "fire activity marks"),
      activeHot: make(activityBlocks(g) * 4, "fire activity: fire"),
      activeCount: make(16, "fire active count"),
    };
    this.sparse = options.sparse ?? true;
    this.origin = options.origin ? [options.origin[0], options.origin[1], options.origin[2]] : [0, 0, 0];
    this.ground = options.ground ?? null;
    this.groundFuel = options.groundFuel ?? null;
    this.surface = options.surface ?? null;
    if (this.groundFuel) {
      const [ox, , oz] = this.origin, dx = g.dx, m = new Float32Array(nx * nz);
      for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) m[i + nx * k] = Math.max(0, this.groundFuel.load(ox + (i + 0.5) * dx, oz + (k + 0.5) * dx));
      device.queue.writeBuffer(this.buffers.fuelMap, 0, m);
    }
    this.floorHeights = new Float32Array(nx * nz);
    if (this.ground) {
      const [ox, oy, oz] = this.origin, dx = g.dx, top = g.size[1] - 2 * dx;
      for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) this.floorHeights[i + nx * k] = Math.min(Math.max(this.ground(ox + (i + 0.5) * dx, oz + (k + 0.5) * dx) - oy, 0), top);
      device.queue.writeBuffer(this.buffers.floor, 0, this.floorHeights);
    }
    this.depositUniform = device.createBuffer({ size: 16 + MAX_DEPOSITS * 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: "fire deposits" });
    this.uniform = device.createBuffer({ size: PARAMS_FLOATS * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: "fire params" });
    this.statsBuffer = device.createBuffer({ size: 64, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, label: "fire stats" });
    this.pipelines = pipelines;
    const src = fireSources(g);
    // temperature mixes as density (harmonic in T), the species as concentrations
    const activity = this.buffers.active;
    this.advector = new Advector(device, this.pipelines, g, { velocity: this.buffers.velocity, scalars: this.buffers.q }, { harmonicX: true, closedFloor: true, activity });
    this.oxygenAdvector = new Advector(device, this.pipelines, g, { velocity: this.buffers.velocity, scalars: this.buffers.q2 }, { closedFloor: true, activity, scalarsOnly: true });
    const { cellA: curl, cellB: force } = this.advector.scratch;
    const b = this.buffers;
    const bind = (name: string, code: string, res: GPUBuffer[]) => this.pipelines.bind(this.pipelines.getPipeline(`fire.${name}.${g.dims.join("x")}`, code), [this.uniform, ...res], `fire ${name}`);
    // (FireSolver keeps this order: buffers, then the kernels that bind them)
    this.objUniform = device.createBuffer({ size: this.objectData.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: "fire objects" });
    // room for every object's field at the largest resolution (64^3 each), so nothing rebinds
    this.objSdf = device.createBuffer({ size: MAX_OBJECTS * 64 * 64 * 64 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label: "fire object fields" });
    this.k = {
      emit: bind("emit", src.emit, [b.q, b.ground, b.active, this.objUniform, this.objSdf, b.floor]),
      curl: bind("curl", src.curl, [b.velocity, curl, b.nut, b.active]),
      force: bind("force", src.force, [curl, b.q, force, b.active]),
      faces: bind("faces", src.faces, [b.velocity, b.q, force, b.beta, this.advector.scratch.faceB, b.nut, b.fuel, b.fuelX, b.active, b.flags, this.objUniform]),
      divergence: bind("divergence", src.divergence, [b.velocity, b.flags, b.expansion, b.rhs, b.active]),
      project: bind("project", src.project, [b.velocity, b.beta, b.pressure, b.flags, b.active]),
      fuel: bind("fuel", src.fuel, [b.q, b.exchange, b.fuel, b.fuelX, b.wetAdd, b.radiant, b.radiantCount, b.active, b.activeRaw, b.flags]),
      soil: bind("soil", src.soil, [b.q, b.exchange, b.soil, b.wetAdd, b.fuel, b.active, b.floor]),
      columns: bind("columns", src.columns, [b.fuel, b.fuelX, b.soil, b.ground, b.core, b.floor]),
      radiant: bind("radiant", src.radiant, [b.reaction, b.radiant, b.radiantCount]),
      clearCount: this.pipelines.bind(this.pipelines.getPipeline(`fire.clearCount`, src.clearCount), [b.radiantCount], "fire clear count"),
      deposit: this.pipelines.bind(this.pipelines.getPipeline(`fire.deposit.${g.dims.join("x")}`, src.deposit), [this.depositUniform, b.fuel, b.fuelX, b.floor, b.fuelMap, options.surface?.buffer ?? b.radiantCount, options.surface?.front ?? options.surface?.buffer ?? b.radiantCount], "fire deposit"),
      combust: bind("combust", src.combust, [b.q, b.expansion, b.reaction, b.exchange, b.q2, this.advector.scratch.cellB, this.oxygenAdvector.scratch.cellB, b.nut, b.active, b.flags]),
      spread: bind("spread", src.spread, [b.soil, b.wetAdd, b.floor]),
    };
    if (options.frontGate && options.surface?.front) {
      const gf = options.groundFuel;
      const sf = options.surface, wrap = (v: number) => ((v / sf.cell) % sf.texels + sf.texels) % sf.texels;
      this.gateUniform = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: "fire gate" });
      device.queue.writeBuffer(this.gateUniform, 0, new Float32Array([wrap(this.origin[0]), wrap(this.origin[2]), FUEL_KINDS[gf?.kind ?? "grass"].index, g.dx]));
      this.kGate = this.pipelines.bind(this.pipelines.getPipeline(`fire.gate.${g.dims.join("x")}`, gateSource(g)), [this.gateUniform, b.fuel, b.fuelX, sf.front!], "fire gate");
    }
    // (the fuel field buffer, 16 B a cell, is made only when a field or a wood object first needs it)
    this.kObjects = {
      solids: bind("solids", solidsSource(g), [b.flags, b.active, this.objUniform, this.objSdf, b.floor]),
    };
    this.kActivity = this.sparse ? {
      mark: bind("mark", markSource(g), [b.q, b.q2, b.velocity, b.active, b.activeRaw]),
      dilate: bind("dilate", dilateSource(g), [b.active, b.activeRaw, b.activeCount, this.objUniform, b.activeHot]),
      clear: this.pipelines.bind(this.pipelines.getPipeline(`fire.clearRaw.${g.dims.join("x")}`, clearRawSource(g)), [b.activeRaw, b.activeCount], "fire clear marks"),
    } : null;
    this.maxPressureIterations = options.pressureIterations ?? 24;
    this.pressure = new GridPoissonSolver(device, this.pipelines, g.dims, { beta: b.beta, flags: b.flags, rhs: b.rhs, x: b.pressure }, {
      maxIterations: options.pressureIterations ?? 24,
      relativeRz: options.pressureTolerance ?? 1e-3,
      smoother: options.pressureSmoother,
      label: "fire pressure",
      sparse: this.sparse,
    });
    this.reset();
  }

  /** Compiles every fire kernel first, so WGSL errors throw with line and column instead of
   * surfacing later as an invalid pipeline. */
  static async create(device: GPUDevice, options: FireSolverOptions): Promise<FireSolver> {
    const [nx, ny, nz] = options.dims;
    const g = new Grid([nx, ny, nz], options.height / ny);
    const pipelines = new PipelineCache(device, sharedKitPipelines(device));
    for (const [name, code] of Object.entries(fireSources(g))) await pipelines.getPipelineChecked(name === "clearCount" ? "fire.clearCount" : `fire.${name}.${g.dims.join("x")}`, code);
    return new FireSolver(device, options, pipelines);
  }

  /** Set the ground alight here on the next step (metres). */
  igniteGround: { x: number; z: number; radius: number } | null = null;

  /** Fuel beds on the ground (grass, brush): set before reset(), which lays them down. */
  beds: FuelBed[] = [];
  /** Individual pieces of fuel (logs, sticks) the scene starts with, laid down by reset(). */
  deposits: FuelDeposit[] = [];
  /** A firelighter: a small gas flame the scene starts with, for a few seconds. */
  starter: { emitter: Emitter; life: number } | null = null;
  /** The scene's pieces (the renderer draws them); reset() restores them. */
  scenePieces: FuelPiece[] = [];

  /** Whole fields of fuel the scene starts with (a tree: rasterFuel output), laid by reset(). */
  fields: Float32Array<ArrayBuffer>[] = [];
  /** A tree's leaves for the renderer (8 floats each: position, size | normal angles, hash, -). */
  leaves: Float32Array<ArrayBuffer> = new Float32Array(0);
  /** The scene's own leaves: reset() restores them (planted trees go, as their fuel does). */
  sceneLeaves: Float32Array<ArrayBuffer> = new Float32Array(0);

  private ensureField(): void {
    if (this.fieldBuffer) return;
    const g = this.grid;
    this.fieldBuffer = this.device.createBuffer({ size: g.cells * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label: "fire fuel field" });
    const code = fireSources(g).field;
    this.fieldKernel = this.pipelines.bind(this.pipelines.getPipeline(`fire.field.${g.dims.join("x")}`, code), [this.fieldBuffer, this.buffers.fuel, this.buffers.fuelX], "fire field");
  }

  /** One pending field into the field buffer (one per step: each upload is consumed by that
   * step's pass); then runField in the step's pass. */
  private stageField(encoder: GPUCommandEncoder | null): void {
    this.ensureField();
    this.put(encoder, this.fieldBuffer!, 0, this.pendingFields.shift()!);
  }
  private woodKernel(): BoundKernel {
    if (!this.kWood) {
      this.ensureField();
      const code = objectWoodSource(this.grid);
      this.kWood = this.pipelines.bind(this.pipelines.getPipeline(`fire.objectWood.${this.grid.dims.join("x")}`, code), [this.uniform, this.fieldBuffer!, this.objUniform, this.objSdf], "fire objectWood");
    }
    return this.kWood;
  }
  private runField(pass: GPUComputePassEncoder): void {
    this.pipelines.runLinear(pass, this.fieldKernel!, this.grid.cells, WG);
  }

  /** Per-step uploads -- the step's parameters, objects, a batch of deposits, a field. With an
   * encoder and the staged writes a host's FireSim gives (stagedWrites), recorded as copies at
   * this point of the encoder: queue.writeBuffer lands before the whole submit, and two steps in
   * one frame's encoder (a scheduler catching up) would both see the second's -- a batch of the
   * scene's fuel laid twice, another never. Otherwise written straight away. */
  private put(encoder: GPUCommandEncoder | null | undefined, buffer: GPUBuffer, offset: number, data: Float32Array<ArrayBuffer>): void {
    if (encoder && this.staged) this.staged.write(encoder, buffer, offset, data);
    else this.device.queue.writeBuffer(buffer, offset, data);
  }
  /** Staged writes for per-step uploads (FireSim's; flushed before its encoder is submitted). */
  staged: StagedWrites | null = null;

  /** The scene's trees (tree.ts), kept so a new window can rasterise them at its own origin. */
  trees: TreeSpec[] = [];

  /** Lays every pending piece of fuel now (deposits, fields, wood objects) instead of over the
   * next steps -- a new window does this before the old window's state is copied over it. */
  flushFuel(): void {
    while (this.pendingDeposits.length || this.pendingFields.length || this.woodPending.size) {
      const enc = this.device.createCommandEncoder();
      this.writeParams(0);
      this.writeObjects(enc, 0);
      const field = this.pendingFields.length > 0, deposits = this.pendingDeposits.length > 0;
      if (field) this.stageField(enc);
      if (deposits) this.stageDeposits(enc);
      const pass = enc.beginComputePass({ label: "fire flush fuel" });
      if (field) this.runField(pass);
      if (deposits) this.runDeposits(pass);
      if (this.woodPending.size) {
        this.pipelines.runLinear(pass, this.woodKernel(), this.grid.cells, WG);
        this.pipelines.runLinear(pass, this.fieldKernel!, this.grid.cells, WG);
        this.woodPending.clear();
      }
      pass.end();
      this.staged?.flush();
      this.device.queue.submit([enc.finish()]);
    }
  }

  private fillPipeline: GPUComputePipeline | null = null;
  /** Fills a buffer of vec4f with one value (on the GPU). */
  private fill(buf: GPUBuffer, v: [number, number, number, number]): void {
    const d = this.device;
    // (from the shared store: one compiled per solver put a compile in the queue each window move)
    this.fillPipeline ??= computePipeline(d, `
@group(0) @binding(0) var<uniform> v: vec4f;
@group(0) @binding(1) var<storage, read_write> b: array<vec4f>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let id = gid.x + gid.y * nwg.x * 64u;
  if (id < arrayLength(&b)) { b[id] = v; }
}`, "fire fill");
    const ub = d.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    d.queue.writeBuffer(ub, 0, new Float32Array(v));
    const enc = d.createCommandEncoder();
    const pass = enc.beginComputePass({ label: "fire fill" });
    pass.setPipeline(this.fillPipeline);
    pass.setBindGroup(0, d.createBindGroup({ layout: this.fillPipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: ub } }, { binding: 1, resource: { buffer: buf } }] }));
    const groups = Math.ceil(buf.size / 16 / 64);
    pass.dispatchWorkgroups(Math.min(groups, 65535), Math.ceil(groups / 65535));
    pass.end();
    d.queue.submit([enc.finish()]);
    ub.destroy();
  }

  /** Adds an object (objects.ts). A wood object's fuel is laid on the next step. */
  addObject(o: SceneObject): void {
    if (this.objects.length >= MAX_OBJECTS) throw new Error(`at most ${MAX_OBJECTS} objects`);
    this.objects.push(o);
    if (o.mode === "wood") this.woodPending.add(o);
  }

  removeObject(o: SceneObject): void {
    this.objects = this.objects.filter((x) => x !== o);
    this.prevPose.delete(o);
  }

  /** Changes an object's mode; turning something into wood lays its fuel. */
  setObjectMode(o: SceneObject, mode: SceneObject["mode"]): void {
    o.mode = mode;
    if (mode === "wood") this.woodPending.add(o);
  }

  private sdfFor(mesh: Mesh): MeshSdf {
    let s = this.sdfCache.get(mesh);
    if (!s) this.sdfCache.set(mesh, (s = buildMeshSdf(this.device, mesh)));
    return s;
  }

  /** Packs the objects (transforms, velocities from how they moved since the last step) and
   * lays out their distance fields in the atlas (copies encoded on `encoder`). */
  private writeObjects(encoder: GPUCommandEncoder, dt: number): void {
    const objs = this.objects.slice(0, MAX_OBJECTS);
    const sdfs = objs.map((o) => this.sdfFor(o.mesh));
    const key = sdfs.map((s) => s.buffer.label + s.dims.join("x") + ":" + [...this.sdfCache.values()].indexOf(s)).join("|");
    if (key !== this.atlasKey) {
      this.atlasKey = key;
      this.atlasOffsets.clear();
      let off = 0;
      for (const s of new Set(sdfs)) {
        this.atlasOffsets.set(s, off);
        encoder.copyBufferToBuffer(s.buffer, 0, this.objSdf, off * 4, s.buffer.size);
        off += s.dims[0] * s.dims[1] * s.dims[2];
      }
    }
    const d = this.objectData;
    d.fill(0);
    d[0] = objs.length;
    objs.forEach((o, i) => {
      const s = sdfs[i]!, b = 4 + i * OBJECT_FLOATS;
      const R = rotationMatrix(o.rotation);
      // world -> local is R^T: its rows are R's columns
      const rows = [0, 1, 2].map((c) => [R[0]![c]!, R[1]![c]!, R[2]![c]!]);
      const prev = this.prevPose.get(o);
      let v = [0, 0, 0], w = [0, 0, 0];
      if (prev && dt > 0) {
        v = [0, 1, 2].map((a) => (o.position[a]! - prev.position[a]!) / dt);
        // angular velocity from R_new R_old^T (small rotation: its skew part / dt)
        const P = rotationMatrix(prev.rotation);
        const M = [0, 1, 2].map((r) => [0, 1, 2].map((c) => R[r]![0]! * P[c]![0]! + R[r]![1]! * P[c]![1]! + R[r]![2]! * P[c]![2]!));
        w = [(M[2]![1]! - M[1]![2]!) / (2 * dt), (M[0]![2]! - M[2]![0]!) / (2 * dt), (M[1]![0]! - M[0]![1]!) / (2 * dt)];
      }
      this.prevPose.set(o, { position: [...o.position], rotation: [...o.rotation] });
      const mode = o.mode === "solid" ? 0 : o.mode === "burning" ? 1 : 2;
      const bound = 0.5 * Math.hypot(...s.extent) * o.size;
      const burn = o.burn ?? DEFAULT_BURN;
      d.set([o.position[0] - this.origin[0], o.position[1] - this.origin[1], o.position[2] - this.origin[2], o.size], b);
      d.set([...rows[0]!, mode], b + 4);
      d.set([...rows[1]!, this.atlasOffsets.get(s) ?? 0], b + 8);
      d.set([...rows[2]!, bound], b + 12);
      d.set([...s.lo, s.dims[0]], b + 16);
      d.set([...s.size, s.dims[1]], b + 20);
      d.set([...v, s.dims[2]], b + 24);
      d.set([...w, 0], b + 28);
      d.set([burn.fuel, burn.temperature, burn.thickness, burn.smoke], b + 32);
      d.set([o.moisture ?? 0.12, this.woodPending.has(o) ? 1 : 0, 0, 0], b + 36);
    });
    this.put(encoder, this.objUniform, 0, d);
  }

  /** Each object's local -> world transform (for drawing): column-major 4x4. */
  objectMatrix(o: SceneObject): Float32Array {
    const R = rotationMatrix(o.rotation), s = o.size;
    return new Float32Array([R[0]![0]! * s, R[1]![0]! * s, R[2]![0]! * s, 0, R[0]![1]! * s, R[1]![1]! * s, R[2]![1]! * s, 0, R[0]![2]! * s, R[1]![2]! * s, R[2]![2]! * s, 0, ...o.position, 1]);
  }

  /** Adds a whole field of fuel at runtime (a planted tree), its wood and its leaves to draw. */
  addField(field: Float32Array<ArrayBuffer>, pieces: FuelPiece[] = [], leaves?: Float32Array<ArrayBuffer>): void {
    this.pendingFields.push(field);
    this.pieces.push(...pieces);
    if (leaves?.length) {
      const all = new Float32Array(this.leaves.length + leaves.length);
      all.set(this.leaves);
      all.set(leaves, this.leaves.length);
      this.leaves = all;
    }
  }

  /** Adds fuel at runtime (the build tools): it lands over the next steps, physically. */
  addFuel(deposits: FuelDeposit[], pieces: FuelPiece[] = []): void {
    this.pendingDeposits.push(...deposits);
    this.pieces.push(...pieces);
  }

  /** The next batch of pending deposits into the deposit uniform; then runDeposits in the pass. */
  private stageDeposits(encoder: GPUCommandEncoder | null): void {
    const batch = this.pendingDeposits.splice(0, MAX_DEPOSITS);
    const d = new Float32Array(4 + MAX_DEPOSITS * 20);
    // (the window's corner in surface texels, reduced mod the map in doubles: the GPU adds window metres)
    const sf = this.surface, wrap = (v: number) => (sf ? ((v / sf.cell) % sf.texels + sf.texels) % sf.texels : -1);
    d.set([batch.length, this.grid.dx, wrap(this.origin[0]), wrap(this.origin[2])], 0);
    batch.forEach((e, i) => {
      const k = FUEL_KINDS[e.kind], o = 4 + i * 20;
      const a = e.angle ?? 0, t = e.tilt ?? 0;
      const height = e.height ?? k.height;
      d.set([e.center[0] - this.origin[0], e.center[1] - this.origin[1], e.center[2] - this.origin[2], k.index], o);
      d.set([Math.cos(a) * Math.cos(t), Math.sin(t), Math.sin(a) * Math.cos(t), e.halfLength ?? 0], o + 4);
      d.set([e.radius ?? 0, e.shape === "stick" ? 0 : (e.load ?? (e.shape === "map" ? 1 : k.load)) / height, e.moisture ?? k.moisture, e.ignite ?? 0], o + 8);
      d.set([e.shape === "stick" ? 0 : e.shape === "box" ? 1 : e.shape === "map" ? 3 : 2, e.shape === "disc" ? (e.radius ?? 0.3) : (e.halfExtents?.[0] ?? 0), e.halfExtents?.[1] ?? 0, height], o + 12);
      d.set([e.patchiness ?? 0, k.runoff, 0, 0], o + 16);
    });
    this.put(encoder, this.depositUniform, 0, d);
  }
  private runDeposits(pass: GPUComputePassEncoder): void {
    this.pipelines.runLinear(pass, this.k.deposit, this.grid.cells, WG);
  }

  /** Clears the fuel and soil, then lays the beds and the scene's pieces of fuel (on the GPU,
   * over the first steps: deposits land MAX_DEPOSITS a step). */
  private resetGround(): void {
    const Ta = this.params.ambient;
    // (filled on the GPU: a big window's buffers are hundreds of MB)
    this.fill(this.buffers.fuel, [0, Ta, 0, 0]);
    this.fill(this.buffers.fuelX, [Ta, 0, 0, 0]);
    this.fill(this.buffers.soil, [0, Ta, 0, Ta]);
    const beds: FuelDeposit[] = this.beds.map((b) => ({
      kind: b.kind,
      shape: b.halfExtents ? "box" : "disc",
      // (beds lie on the window's floor: the ground, at origin y)
      center: [b.center[0], this.origin[1], b.center[1]],
      radius: b.radius,
      halfExtents: b.halfExtents,
      load: b.load,
      height: b.height,
      moisture: b.moisture,
      patchiness: b.patchiness ?? 0.3,
    }));
    // a bed's ignition is a hot disc on it: a small extra bed-shaped deposit carries the heat
    const ignitions: FuelDeposit[] = this.beds.filter((b) => b.ignite).map((b) => ({
      kind: b.kind,
      shape: "disc",
      center: [b.ignite!.center[0], this.origin[1], b.ignite!.center[1]],
      radius: b.ignite!.radius,
      load: 1e-4,
      height: b.height,
      ignite: b.ignite!.temperature,
    }));
    // the host's ground fuel under everything
    const gf = this.groundFuel, map: FuelDeposit[] = gf ? [{ kind: gf.kind ?? "grass", shape: "map", center: [this.origin[0], this.origin[1], this.origin[2]], height: gf.height ?? FUEL_KINDS[gf.kind ?? "grass"].height, patchiness: 0.4 }] : [];
    this.pendingDeposits = [...map, ...beds, ...ignitions, ...this.deposits];
    this.pendingFields = [...this.fields];
    this.objects = [...this.sceneObjects];
    this.prevPose.clear();
    for (const o of this.objects) if (o.mode === "wood") this.woodPending.add(o);
    this.leaves = this.sceneLeaves;
    this.pieces.length = 0;
    this.pieces.push(...this.scenePieces);
  }

  reset(): void {
    this.resetGround();
    const g = this.grid;
    this.fill(this.buffers.q, [this.params.ambient, 0, 0, 0]);
    this.fill(this.buffers.q2, [1, 0, 0, 0]);
    const b = this.buffers;
    const enc = this.device.createCommandEncoder();
    for (const buf of [b.velocity, b.expansion, b.pressure, b.rhs, b.reaction, b.exchange, b.wetAdd, b.radiantCount, b.ground, b.core]) enc.clearBuffer(buf);
    this.device.queue.submit([enc.finish()]);
    // sparse: every block settles on the first step (scratch and flags to the quiet state),
    // then wakes where something is; dense: always active
    this.device.queue.writeBuffer(b.active, 0, new Uint32Array(activityBlocks(g)).fill(this.sparse ? 1 : 0xffff));
    this.device.queue.writeBuffer(b.activeRaw, 0, new Uint32Array(activityBlocks(g)));
    this.time = 0;
  }

  private writeParams(dt: number, encoder?: GPUCommandEncoder): void {
    const p = this.params, d = this.paramData, g = this.grid;
    d.fill(0);
    d.set([dt, g.dx, 1 / g.dx, this.time], 0);
    d.set([p.ambient, p.ignition, p.burnRate, p.heatRelease], 4);
    d.set([p.sootYield, p.expansion, p.cooling, p.disturbanceScale / g.dx], 8);
    d.set([p.smokeDecay, p.fuelDecay, p.buoyancy, p.smokeWeight], 12);
    d.set([p.vorticity, p.turbulence, p.turbulenceScale * g.dx, p.damping], 16);
    d.set([p.maxTemperature, p.steamBuoyancy, p.steamDecay, p.radiationReach / g.dx], 20);
    d.set([p.groundBoil, p.wetQuench, p.groundDrying, 0], 24);
    d.set([p.pyrolysisRate, p.fuelPerKg, p.charHeat, p.pyrolysisTemperature], 28);
    const ig = this.igniteGround;
    d.set([p.bedHeight, ig ? (ig.x - this.origin[0]) / g.dx : 0, ig ? (ig.z - this.origin[2]) / g.dx : 0, ig ? ig.radius / g.dx : 0], 32);
    this.igniteGround = null;
    d.set([p.gasAbsorption, p.sootAbsorption, p.smagorinsky, p.variableDensity ? 1 : 0], 36);
    d.set([p.bedDrag, p.momentumViscosity, p.disturbance, p.shredding], 40);
    d.set([...p.wind, p.windStrength], 44);
    const o = this.obstacle;
    if (o) d.set([(o.center[0] - this.origin[0]) / g.dx, (o.center[1] - this.origin[1]) / g.dx, (o.center[2] - this.origin[2]) / g.dx, o.radius / g.dx, ...o.velocity], 48);
    const emitters = this.emitters.slice(0, MAX_EMITTERS);
    d[55] = emitters.length;
    emitters.forEach((e, i) => {
      const o = 56 + i * EMITTER_FLOATS, ext = e.halfExtents ?? [e.radius, e.radius, e.radius], v = e.velocity ?? [0, 0, 0];
      d.set([(e.position[0] - this.origin[0]) / g.dx, (e.position[1] - this.origin[1]) / g.dx, (e.position[2] - this.origin[2]) / g.dx, e.radius / g.dx], o);
      d.set([v[0], v[1], v[2], e.fuel], o + 4);
      d.set([e.temperature, e.shape === "box" ? 1 : 0, e.flicker ?? 0.5, e.smoke ?? 0], o + 8);
      d.set([ext[0] / g.dx, ext[1] / g.dx, ext[2] / g.dx, e.gust ?? 0], o + 12);
      d.set([e.dust ?? 0, 0, 0, 0], o + 16);
    });
    this.put(encoder, this.uniform, 0, d);
    const still: [number, number, number] = p.windStrength > 0 ? [p.wind[0], p.wind[1], p.wind[2]] : [0, 0, 0];
    this.advector.setParams(this.device.queue, dt, [p.ambient, 0, 0, 0], p.maccormack, still);
    this.oxygenAdvector.setParams(this.device.queue, dt, [1, 0, 0, 0], p.maccormack, still);
  }

  /** Encodes one step of `dt` seconds; writes its parameters now. With `profiler`, each
   * stage gets its own timestamped pass (for scripts/profile.ts; slower than one pass). */
  step(encoder: GPUCommandEncoder, dt: number, profiler?: TimestampProfiler): void {
    this.beginStep(encoder, dt);
    if (profiler) {
      for (const [, label, encode] of this.stages(encoder)) {
        const p = profiler.beginPass(encoder, label);
        encode(p);
        p.end();
      }
      this.time += dt;
    } else for (let i = 0; i < STEP_SLICES; i++) this.encodeSlice(encoder, i);
    // (a whole step, submitted by the caller next: its staged uploads go now)
    this.staged?.flush();
  }

  /** A step spread over several frames (stack/scheduler.ts): beginStep writes its parameters, then
   * encodeSlice(0 .. STEP_SLICES - 1) its work in order, each slice its own pass (timed with
   * `timestampWrites`). Nothing else steps this solver until the last slice. */
  beginStep(encoder: GPUCommandEncoder, dt: number): void {
    this.writeParams(dt, encoder);
    this.writeObjects(encoder, dt);
    this.stepDt = dt;
  }

  encodeSlice(encoder: GPUCommandEncoder, slice: number, timestampWrites?: GPUComputePassTimestampWrites): void {
    const stages = this.stages(encoder, slice);
    const pass = encoder.beginComputePass({ label: `fire step ${slice}`, ...(timestampWrites ? { timestampWrites } : {}) });
    for (const [s, , encode] of stages) if (s === slice) encode(pass);
    pass.end();
    if (slice === STEP_SLICES - 1) this.time += this.stepDt;
  }
  private stepDt = 0;

  /** The step's stages in order: (slice, label, encode). Slices cut it into parts of similar
   * cost: the forces, the pressure solve, transport, the fire. */
  private stages(encoder: GPUCommandEncoder, slice?: number): [number, string, (pass: GPUComputePassEncoder) => void][] {
    const g = this.grid;
    const run = (k: BoundKernel, count: number) => (p: GPUComputePassEncoder) => this.pipelines.runLinear(p, k, count, WG);
    const list: [number, string, (pass: GPUComputePassEncoder) => void][] = [];
    // (uploads are staged here, outside any pass, when the list is for slice 0 or the whole step)
    const first = slice === undefined || slice === 0;
    if (first && this.pendingFields.length) { this.stageField(encoder); list.push([0, "field", (p) => this.runField(p)]); }
    if (first && this.pendingDeposits.length) { this.stageDeposits(encoder); list.push([0, "deposit", (p) => this.runDeposits(p)]); }
    if (first && this.woodPending.size) {
      // lay the wood objects' interiors as fuel (this step's uniform flags them)
      list.push([0, "wood", (p) => {
        this.pipelines.runLinear(p, this.woodKernel(), g.cells, WG);
        this.pipelines.runLinear(p, this.fieldKernel!, g.cells, WG);
        this.woodPending.clear();
      }]);
    }
    list.push(
      [0, "solids", run(this.kObjects.solids, g.cells)],
      [0, "advect u", (p) => this.advector.encodeVelocity(p)],
      [0, "emit", run(this.k.emit, g.cells)],
      [0, "curl", run(this.k.curl, g.cells)],
      [0, "force", run(this.k.force, g.cells)],
      [0, "faces", run(this.k.faces, g.faces)],
      [0, "divergence", run(this.k.divergence, g.cells)],
      [1, "pressure", (p) => this.pressure.encode(p)],
      [2, "project", run(this.k.project, g.faces)],
      [2, "advect q", (p) => {
        this.advector.encodeScalars(p);
        this.oxygenAdvector.encodeScalars(p);
      }],
      [2, "soil", run(this.k.soil, g.dims[0] * g.dims[2])],
      [2, "fuel", run(this.k.fuel, g.cells)],
      ...(this.kGate ? [[2, "gate", run(this.kGate, g.cells)] as [number, string, (pass: GPUComputePassEncoder) => void]] : []),
      [3, "combust", run(this.k.combust, g.cells)],
      [3, "radiant", (p) => {
        this.pipelines.run(p, this.k.clearCount, 1);
        const rb = radiantBlock(g);
        this.pipelines.run(p, this.k.radiant, Math.ceil(g.dims[0] / rb), Math.ceil(g.dims[1] / rb), Math.ceil(g.dims[2] / rb));
      }],
      [3, "spread", run(this.k.spread, g.dims[0] * g.dims[2])],
      [3, "columns", run(this.k.columns, g.dims[0] * g.dims[2])],
    );
    if (this.kActivity) {
      const ka = this.kActivity;
      list.push([3, "activity", (p) => {
        this.pipelines.runLinear(p, ka.mark, g.cells, WG);
        this.pipelines.runLinear(p, ka.dilate, activityBlocks(g), WG);
        this.pipelines.runLinear(p, ka.clear, activityBlocks(g), WG);
      }]);
    }
    return list;
  }

  /** Copies the pressure solve's scalars for a later readStats() (once in a while). */
  encodeStats(encoder: GPUCommandEncoder): boolean {
    if (this.statsPending) return false;
    encoder.copyBufferToBuffer(this.pressure.scalars, 0, this.statsBuffer, 0, Math.min(48, this.pressure.scalars.size));
    encoder.copyBufferToBuffer(this.buffers.activeCount, 0, this.statsBuffer, 48, 16);
    return true;
  }

  async readStats(): Promise<void> {
    if (this.statsPending) return;
    this.statsPending = true;
    try {
      try {
        await this.statsBuffer.mapAsync(GPUMapMode.READ);
      } catch {
        // the solver was destroyed (a rebuild) while this read was in flight
        return;
      }
      const s = new Float32Array(this.statsBuffer.getMappedRange().slice(0));
      this.statsBuffer.unmap();
      this.lastIterations = s[POISSON_SCALAR.ITERATIONS] ?? 0;
      if (this.sparse) this.activeFraction = new Uint32Array(s.buffer)[13]! / activityBlocks(this.grid);
      // Iterations past convergence still cost a full-grid dispatch each (they exit early),
      // so encode what the solve actually needs plus a margin, not a fixed worst case.
      this.pressure.maxIterations = Math.min(this.maxPressureIterations, Math.max(4, Math.ceil(this.lastIterations) + 3));
    } finally {
      this.statsPending = false;
    }
  }

  destroy(): void {
    this.gateUniform?.destroy();
    for (const b of Object.values(this.buffers)) b.destroy();
    this.advector.destroy();
    this.oxygenAdvector.destroy();
    for (const buf of [this.buffers.active, this.buffers.activeRaw, this.buffers.activeHot, this.buffers.activeCount, this.objUniform, this.objSdf]) buf.destroy();
    for (const sdf of this.sdfCache.values()) sdf.buffer.destroy();
    this.pressure.destroy();
    this.uniform.destroy();
    this.depositUniform.destroy();
    this.fieldBuffer?.destroy();
    this.statsBuffer.destroy();
  }
}
