import { createStorageBuffer, HASH_WGSL, type BoundKernel, type PipelineCache } from "webgpu-compute-kit";
import type { GridLayout } from "./scene.js";
import { LINEAR_ENTRY, prelude, SAMPLE_WGSL, WG, type ShaderConfig } from "./shaders.js";

/**
 * White water: spray, foam and bubbles, after Ihmsen, Akinci, Akinci and Teschner,
 * "Unified Spray, Foam and Air Bubbles for Particle-Based Fluids" (The Visual Computer 28,
 * CGI 2012), on the grid.
 *
 * Diffuse particles are a secondary system the liquid drives but never feels:
 *   - Emission, per liquid cell near the air: three potentials from the grid velocity, each
 *     ramped between a low and high threshold to [0, 1] -- trapped air (vorticity |curl u|,
 *     where the flow churns), wave crests (the speed out through the surface, where it is
 *     thrown off), and kinetic energy (only fast liquid makes white water). The cell emits
 *     energy * (trapped air * K_TA + crest * K_WC) particles per second, stochastically
 *     rounded, at random points in the cell with the grid's velocity there.
 *   - Particles live in a ring buffer: the newest overwrite the oldest once it is full, and
 *     each one fades out over its lifetime.
 *   - Each step a particle moves by where it is (Ihmsen's classification, from the cell
 *     types): in air it is spray, ballistic under gravity; at the surface (liquid with air
 *     next to it) foam, carried by the flow and ageing; deeper, a bubble -- buoyant, dragged
 *     toward the flow, ageing slowly. Solids, drains and the tank's floor and walls end it.
 *
 * The renderer splats them into the surface texture's spare channel (render-shaders.ts):
 * foam whitens the liquid's surface, spray scatters light in the air, bubbles in the water.
 */

/** Emission thresholds [low, high] and rates, for scenes at the ~1 m scale Tide uses, at each
 * scene's own resolution (see whitewaterRefinement for finer grids). */
const TRAPPED_AIR = [6, 40] as const; // vorticity, 1/s
const WAVE_CREST = [0.6, 2.5] as const; // speed out through the surface, m/s
const KINETIC = [0.5, 5] as const; // 0.5 |u|^2, m^2/s^2
/** The trapped-air thresholds scale by refinement^VORTICITY_EXPONENT and the emission rate by
 * refinement^-RATE_EXPONENT (whitewaterRefinement). Live white water per surface cell, double
 * dam break, against detail 1 (npm run whitewater:check, s 1-4): unscaled, detail 3 carried
 * 3.2-3.7x as much (the white curtain); with these, 0.75-1.05x at detail 3 and 0.82-0.93x at
 * detail 5 (s 1-3). (Exponents 1 and 1: 0.57-0.80x.) */
const VORTICITY_EXPONENT = 1;
const RATE_EXPONENT = 0.75;
/** Particles per second from a fully churning (or fully cresting), fast surface cell. */
const K_TA = 60;
const K_WC = 60;
/** Most particles one cell emits in one step. */
const MAX_EMIT = 8;
/** Seconds a particle lives (each draws from [0.5, 1.5] of it); spray ages at a quarter and
 * bubbles at half the rate, foam at full. */
const LIFETIME = 2.5;
/** Bubbles: upward acceleration in units of gravity, and the fraction of the gap to the flow's
 * velocity closed each step. */
const BUOYANCY = 2.0;
const DRAG = 0.3;

/** Particle kinds (velocity.w's whole part), for the renderer. */
export const WHITEWATER_KIND = { SPRAY: 0, FOAM: 1, BUBBLE: 2 } as const;
/** velocity.w = kind + AIR_SCALE * air: air eases toward 1 while the particle is spray (over AIR_TAU_IN seconds) and
 * toward 0 otherwise (over AIR_TAU_OUT: a particle flipping every step stays nearly all in). Near the surface the kind flips step to step (cells there change type as the surface moves, and a particle
 * on a cell boundary crosses back and forth); the neural spray draws by air instead, so those particles don't blink.
 * (AIR_SCALE < 0.5 keeps the kind tests -- w < 0.5 spray, w > 1.5 bubble -- as they were.) */
export const AIR_SCALE = 0.45;
const AIR_TAU_IN = 0.03;
const AIR_TAU_OUT = 0.15;

/** How much finer than its own resolution a scene's grid is (Scene.baseCellsPerMeter; 1 when
 * unset). The emission was tuned at each scene's own resolution, and two of its inputs grow as
 * cells shrink: the vorticity a grid resolves (a shear layer a cell or two thick reads about
 * 1/dx, so the trapped-air thresholds scale with the refinement r), and the surface cells that
 * emit. White water renders by particles per cell volume (render-shaders.ts foamNorm), so with
 * the same per-cell rate a finer grid would whiten the same area just as much -- but more of its
 * cells sit in the churn, and its thinner cells turn over faster, so the rate per cell comes down
 * too (by r^-0.75, measured). Measured by npm run whitewater:check (live white water per surface
 * cell, double dam break, detail 1 vs 3). */
export function whitewaterRefinement(scene: { cellsPerMeter: number; baseCellsPerMeter?: number }): number {
  return Math.max(1, scene.cellsPerMeter / (scene.baseCellsPerMeter ?? scene.cellsPerMeter));
}

/** Ring capacity: 200k at 32 cells per meter, growing with the surface's cell count (the
 * square of the resolution), up to 4M. Measured live counts (npm run peaks, dam break
 * to 6 s): peak 54k at 48 cells/m and 283k at 80/m, ~2.75 s in -- 4-8x under this; a busier
 * scene only recycles its oldest foam sooner. (Was 5x this: 2-5% of the ring was ever alive,
 * and advect visits every slot every step.) */
export function whitewaterCapacity(grid: GridLayout, scale = 1): number {
  const tide = Math.round(Math.min(4e6, Math.max(2e5, 2e5 * (1 / (32 * grid.dx)) ** 2)));
  // A scene at a larger scale has a wider surface, in cells, than a tank: room for as many per
  // surface column as the tanks', up to 16M.
  return scale > 1 ? Math.max(tide, Math.min(16e6, 24 * grid.nx * grid.nz)) : tide;
}

/** What the white water's tuning (the constants above, set on ~1 m tanks at each scene's own
 * resolution) is scaled by for a scene. */
export interface WhitewaterTuning {
  /** whitewaterRefinement: how much finer than its own resolution the grid is. */
  refinement: number;
  /** The scene's length scale against the ~1 m tanks (Scene.scale): by Froude similarity, speeds
   * scale by its square root, kinetic energy by it, times (lifetimes, rates' seconds) by its
   * square root, and vorticity (1/s) by one over it. */
  scale: number;
  /** The wind (m/s, along x and z): spray in the air is dragged towards it, and foam drifts with
   * a few percent of it (wind drift). Zero: still air. */
  wind: [number, number];
  /** A wind sea's whitecaps (scenes whose sea has waves and wind): see WHITECAP_RATE. */
  whitecaps?: { level: number; amplitude: number; orbital: number; wind: number };
  /** The ring's capacity, when the scene sets it (Scene.whitewaterSlots): unset, whitewaterCapacity. */
  slots?: number;
  /** Spray thrown off moving hulls (scenes with two-way coupled bodies): see HULL_SLAM. */
  hulls?: boolean;
  /** With hulls: the impact sheet (Scene.hullImpact; see HullImpact). */
  hullImpact?: Required<HullImpact>;
}

/**
 * The impact sheet: a bow slamming down into the sea throws a sheet of water out sideways off its flare,
 * far faster than it came in (a wedge's jet), that tears into spray in the air. Hull spray (HULL_SLAM) sees
 * the water moving off the hull; this sees the hull moving into the water: a surface cell beside a solid
 * whose velocity into it, vn (m/s, the hull's own: along the cell's outward normal, plus its speed down -- a
 * plunging hull displaces the water at its waterline), passes speed[0] (above a ship's ordinary pitching) emits
 * at `rate` per cell per second times the ramp of vn up to speed[1], squared, launched out along the normal's
 * level part `up` of the way to vertical (a shallow sheet off the flare, not a column), at launch[0]..launch[1]
 * times vn (at most maxSpeed), living `life` seconds and more. Off unless a scene asks for it.
 */
export interface HullImpact {
  rate?: number;
  speed?: [number, number];
  launch?: [number, number];
  up?: number;
  maxSpeed?: number;
  life?: number;
  /** Seconds (from, to) the fresh sheet flies before the wind's drag takes it (see IMPACT_MARK). */
  shelter?: [number, number];
}
export const HULL_IMPACT_DEFAULTS: Required<HullImpact> = { rate: 20000, speed: [5, 10], launch: [1.5, 2.5], up: 0.45, maxSpeed: 25, life: 2.0, shelter: [0.15, 0.2] };

/** Fresh impact spray flies out as a sheet before the wind takes it (HullImpact.shelter): while sheltered its
 * life carries a mark, IMPACT_MARK + SHELTER_QUANTUM-steps left * 4 + the life itself (under 4 s), and the advect
 * skips the wind's drag. The steps count down one in SHELTER_QUANTUM seconds on average (a coin per step: the
 * advect keeps no clock), so the shelter ends in about the time asked, jittered. The renderers read life only
 * as clamp(life / 0.5), so a marked particle draws as any live one. */
const IMPACT_MARK = 1000;
const SHELTER_QUANTUM = 0.05;

export const NO_TUNING: WhitewaterTuning = { refinement: 1, scale: 1, wind: [0, 0] };

/**
 * Whitecaps. A gale breaks the sea's crests at every scale, most of them far below any grid's
 * (a wave a few metres long spilling, spindrift torn off a crest); the emission above sees only
 * what the grid resolves breaking. So a windy sea also emits from surface cells high on a crest
 * and moving downwind -- the crests the wind is breaking --: `rise`, the cell's height above the
 * sea's level in units of the waves' amplitude (half the significant height), ramped over
 * WHITECAP_RISE, times its downwind speed in units of the waves' orbital speed (pi Hs / Tp),
 * ramped over WHITECAP_SPEED, times (wind / 20 m/s)^2, at WHITECAP_RATE per surface cell per
 * second (by the refinement's rate scaling, as the rest). WHITECAP_SPRAY of it is torn off into
 * the air as spindrift (launched downwind, at WHITECAP_LAUNCH of the wind, and up), the rest
 * lies on the crest as foam that lives WHITECAP_LIFE seconds -- far longer than a tank's -- so
 * it trails off the back of the wave in streaks.
 */
const WHITECAP_RISE = [0.35, 1.1] as const;
const WHITECAP_SPEED = [0.3, 1.2] as const;
const WHITECAP_RATE = 30;
const WHITECAP_SPRAY = 0.5;
const WHITECAP_LAUNCH = [0.25, 0.08] as const;
const WHITECAP_LIFE = 10;

/**
 * Hull spray. A bow slamming into a sea (or a sea slamming into a hull) drives a sheet of water up and
 * out along the plating that breaks into spray far finer than the grid: a surface cell beside a solid
 * emits at HULL_RATE times the ramp of the water's speed relative to the hull (m/s, full-scale scenes)
 * over HULL_SLAM -- upward and outward motion counting, water running down the side not -- as spray,
 * launched at its own velocity plus HULL_LAUNCH of that relative speed up and out from the hull. Only in
 * full-scale scenes with two-way coupled bodies (WhitewaterTuning.hulls).
 */
const HULL_SLAM = [1.5, 5.0] as const;
const HULL_RATE = 160;
const HULL_LAUNCH = 0.6;
/** The hull spray's kick: out along the plating's normal and this much up (1.2 threw it up the hull face as a
 * puff the wind laid over the deckhouse; the impact sheet is the outward throw). */
const HULL_KICK_UP = 0.6;
/** The hull spray's emission (see HULL_SLAM), inside emitSource's per-cell body (c, x, u). */
function hullSprayWgsl(rateScale: number, capacity: number, impact?: Required<HullImpact>): string {
  const n = (v: number) => v.toFixed(5);
  return /* wgsl */ `
  // Hull spray: a surface cell beside a solid, the water moving fast up or off the hull.
  {
    var out = vec3f(0.0);
    for (var a = 0u; a < 6u; a = a + 1u) {
      var o = vec3i(0);
      o[a / 2u] = select(-1, 1, (a & 1u) == 1u);
      if (cellInRange(c + o) && isSolidCell(c + o)) { out = out - vec3f(o); }
    }
    if (dot(out, out) > 0.0) {
      let nh = normalize(out);
      let rel = u - solidVelocityAt(x);
      let push = max(dot(rel, nh), 0.0) + max(rel.y, 0.0);
      let slam = clamp((push - ${n(HULL_SLAM[0])}) / ${n(HULL_SLAM[1] - HULL_SLAM[0])}, 0.0, 1.0);
      let hullRate = ${n(HULL_RATE * rateScale)} * slam * slam;
      let hullHash = pcgHash(id ^ pcgHash(params.step ^ pcgHash(params.seed ^ 0x6a09e667u)));
      let hulls = min(u32(floor(hullRate * params.dt + rand01(hullHash))), ${MAX_EMIT}u);
      for (var k = 0u; k < hulls; k = k + 1u) {
        let r = pcgHash(hullHash + k * 0x9e3779b9u);
        let p = (vec3f(c) + vec3f(rand01(r), 0.5 + 0.5 * rand01(r ^ 0x68bc21ebu), rand01(r ^ 0x02e5be93u))) * params.dx;
        let kick = ${n(HULL_LAUNCH)} * push * (0.5 + rand01(r ^ 0x3c6ef372u));
        let v = sampleVelocity(p, 0u) + kick * normalize(nh + vec3f(0.0, ${n(HULL_KICK_UP)}, 0.0));
        let life = ${n(LIFETIME)} * (0.5 + rand01(r ^ 0x1b873593u));
        let slot = atomicAdd(&head[0], 1u) % ${capacity}u;
        positions[slot] = vec4f(p, life);
        velocities[slot] = vec4f(v, ${WHITEWATER_KIND.SPRAY}.0);
      }
${impact ? impactWgsl(impact, rateScale, capacity) : ""}
    }
  }`;
}

/** The impact sheet's emission (HullImpact), inside hullSprayWgsl's block (c, x, nh). */
function impactWgsl(m: Required<HullImpact>, rateScale: number, capacity: number): string {
  const n = (v: number) => v.toFixed(5);
  return /* wgsl */ `
      // the impact sheet: the hull driving into the water -- towards the cell, or down past it (a surface
      // cell beside the plating, the hull plunging: the water it displaces is thrown out at the waterline)
      let vs = solidVelocityAt(x);
      let vn = max(dot(vs, nh), 0.0) + max(-vs.y, 0.0);
      let hit = clamp((vn - ${n(m.speed[0])}) / ${n(m.speed[1] - m.speed[0])}, 0.0, 1.0);
      // only at the waterline beside the plating (air above, the normal mostly level): under a dropping hull's
      // bottom the cells beside it are surface too (the air it drags down), and a sheet thrown from there
      // went into the water, not out
      let above = c + vec3i(0, 1, 0);
      let waterline = cellInRange(above) && !liquidAt(above) && !isSolidCell(above);
      var side = vec3f(nh.x, 0.0, nh.z);
      let impRate = select(0.0, ${n(m.rate * rateScale)} * hit * hit, waterline && dot(side, side) > 0.25);
      let impHash = pcgHash(id ^ pcgHash(params.step ^ pcgHash(params.seed ^ 0xbb67ae85u)));
      let imps = min(u32(floor(impRate * params.dt + rand01(impHash))), ${MAX_EMIT}u);
      // out along the normal's level part
      for (var k = 0u; k < imps; k = k + 1u) {
        let r = pcgHash(impHash + k * 0x9e3779b9u);
        let dir = normalize(normalize(side) + vec3f(0.0, ${n(m.up)}, 0.0) + 0.15 * (vec3f(rand01(r ^ 0x9b05688cu), rand01(r ^ 0x1f83d9abu), rand01(r ^ 0x5be0cd19u)) - 0.5));
        let speed = min(vn * mix(${n(m.launch[0])}, ${n(m.launch[1])}, rand01(r ^ 0x3c6ef372u)), ${n(m.maxSpeed)});
        let p = (vec3f(c) + vec3f(rand01(r), 0.5 + 0.5 * rand01(r ^ 0x68bc21ebu), rand01(r ^ 0x02e5be93u))) * params.dx;
        let v = sampleVelocity(p, 0u) + speed * dir;
        let life = min(${n(m.life)} * (0.6 + 0.8 * rand01(r ^ 0x1b873593u)), 3.99);
        let steps = round(mix(${n(m.shelter[0] / SHELTER_QUANTUM)}, ${n(m.shelter[1] / SHELTER_QUANTUM)}, rand01(r ^ 0x7137449u)));
        let slot = atomicAdd(&head[0], 1u) % ${capacity}u;
        positions[slot] = vec4f(p, select(life, ${n(IMPACT_MARK)} + 4.0 * steps + life, steps > 0.0));
        velocities[slot] = vec4f(v, ${WHITEWATER_KIND.SPRAY}.0);
      }`;
}

/** Seconds for airborne spray to take up the wind (a millimetre droplet, at full scale). */
const SPRAY_WIND_TIME = 0.4;
/** Foam's drift with the wind, as a share of the wind speed (the surface's wind drift). */
const FOAM_WIND_DRIFT = 0.03;

/** The white water's tuning for a scene (refinement, scale, and its sea's wind). */
export function whitewaterTuning(scene: { cellsPerMeter: number; baseCellsPerMeter?: number; scale?: number; whitewaterSlots?: number; bodies?: unknown[]; hullImpact?: HullImpact | boolean; sea?: { level: number; waves?: { height: number; period: number; direction?: number; wind?: number } } }): WhitewaterTuning {
  const waves = scene.sea?.waves;
  const wind = waves?.wind ?? 0;
  const dir = waves?.direction ?? 0;
  const hulls = (scene.bodies?.length ?? 0) > 0 && (scene.scale ?? 1) > 1;
  return {
    refinement: whitewaterRefinement(scene),
    scale: scene.scale ?? 1,
    wind: [wind * Math.cos(dir), wind * Math.sin(dir)],
    whitecaps: waves && wind > 0 ? { level: scene.sea!.level, amplitude: waves.height / 2, orbital: (Math.PI * waves.height) / waves.period, wind } : undefined,
    ...(scene.whitewaterSlots ? { slots: Math.round(scene.whitewaterSlots) } : {}),
    hulls,
    hullImpact: hulls && scene.hullImpact ? { ...HULL_IMPACT_DEFAULTS, ...(scene.hullImpact === true ? {} : scene.hullImpact) } : undefined,
  };
}

const AIR_NEAR_WGSL = /* wgsl */ `
fn liquidAt(c: vec3i) -> bool { return cellInRange(c) && (cellType[cellIndex(c)] & 2u) != 0u; }
// Open (not solid) and not liquid; outside the tank is wall, not air.
fn airAt(c: vec3i) -> bool { return cellInRange(c) && !isSolidCell(c) && (cellType[cellIndex(c)] & 2u) == 0u; }
fn airNeighbours(c: vec3i) -> u32 {
  var n = 0u;
  for (var a = 0u; a < 6u; a = a + 1u) {
    var o = vec3i(0);
    o[a / 2u] = select(-1, 1, (a & 1u) == 1u);
    n = n + u32(airAt(c + o));
  }
  return n;
}`;

function emitSource(cfg: ShaderConfig, capacity: number, tuning: WhitewaterTuning): string {
  const { refinement, scale } = tuning;
  const time = Math.sqrt(scale);
  const vorticityScale = refinement ** VORTICITY_EXPONENT / time;
  const trappedAir = [TRAPPED_AIR[0] * vorticityScale, TRAPPED_AIR[1] * vorticityScale] as const;
  const waveCrest = [WAVE_CREST[0] * time, WAVE_CREST[1] * time] as const;
  const kinetic = [KINETIC[0] * scale, KINETIC[1] * scale] as const;
  const rateScale = refinement ** -RATE_EXPONENT / time;
  const caps = tuning.whitecaps;
  const ramp = (x: string, [lo, hi]: readonly [number, number]) => `clamp((${x} - ${lo.toFixed(4)}) / ${(hi - lo).toFixed(4)}, 0.0, 1.0)`;
  return `${prelude(cfg)}
@group(0) @binding(1) var<storage, read> gridVel: array<f32>;
@group(0) @binding(2) var<storage, read> cellType: array<u32>;
@group(0) @binding(3) var<storage, read_write> positions: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> velocities: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> head: array<atomic<u32>>;
${SAMPLE_WGSL}
${HASH_WGSL}
${AIR_NEAR_WGSL}
${LINEAR_ENTRY}
  if (id >= params.numCells) { return; }
  let c = cellCoords(id);
  if (!liquidAt(c) || airNeighbours(c) == 0u) { return; }
  let x = cellCenter(c);
  let u = sampleVelocity(x, 0u);
  let energy = ${ramp("0.5 * dot(u, u)", kinetic)};
${caps ? whitecapWgsl(caps, tuning.wind, rateScale * time, capacity) : ""}
${tuning.hulls ? hullSprayWgsl(rateScale * time, capacity, tuning.hullImpact) : ""}
  if (energy <= 0.0) { return; }
  // Vorticity by central differences of the sampled field, a cell either side.
  let h = params.dx;
  let dudx = (sampleVelocity(x + vec3f(h, 0.0, 0.0), 0u) - sampleVelocity(x - vec3f(h, 0.0, 0.0), 0u)) / (2.0 * h);
  let dudy = (sampleVelocity(x + vec3f(0.0, h, 0.0), 0u) - sampleVelocity(x - vec3f(0.0, h, 0.0), 0u)) / (2.0 * h);
  let dudz = (sampleVelocity(x + vec3f(0.0, 0.0, h), 0u) - sampleVelocity(x - vec3f(0.0, 0.0, h), 0u)) / (2.0 * h);
  let curl = vec3f(dudy.z - dudz.y, dudz.x - dudx.z, dudx.y - dudy.x);
  let trapped = ${ramp("length(curl)", trappedAir)};
  // Outward normal: toward the air neighbours.
  var n = vec3f(0.0);
  for (var a = 0u; a < 6u; a = a + 1u) {
    var o = vec3i(0);
    o[a / 2u] = select(-1, 1, (a & 1u) == 1u);
    if (airAt(c + o)) { n = n + vec3f(o); }
  }
  let crest = select(0.0, ${ramp("dot(u, normalize(n))", waveCrest)}, dot(n, n) > 0.0);
  // Not in the open sea's relaxation zone (sea.ts seaCalm): its forcing is not breaking.
  let rate = energy * (${(K_TA * rateScale).toFixed(3)} * trapped + ${(K_WC * rateScale).toFixed(3)} * crest) * seaCalm(x);
  let hash = pcgHash(id ^ pcgHash(params.step ^ pcgHash(params.seed ^ 0x5bd1e995u)));
  let count = min(u32(floor(rate * params.dt + rand01(hash))), ${MAX_EMIT}u);
  for (var k = 0u; k < count; k = k + 1u) {
    let r = pcgHash(hash + k * 0x9e3779b9u);
    let p = (vec3f(c) + vec3f(rand01(r), rand01(r ^ 0x68bc21ebu), rand01(r ^ 0x02e5be93u))) * params.dx;
    let life = ${(LIFETIME * time).toFixed(3)} * (0.5 + rand01(r ^ 0x1b873593u));
    let slot = atomicAdd(&head[0], 1u) % ${capacity}u;
    positions[slot] = vec4f(p, life);
    velocities[slot] = vec4f(sampleVelocity(p, 0u), ${WHITEWATER_KIND.FOAM}.0);
  }
}
`;
}

/** The whitecaps' emission (see WHITECAP_RATE), inside emitSource's per-cell body (c, x, u). */
function whitecapWgsl(caps: NonNullable<WhitewaterTuning["whitecaps"]>, wind: [number, number], rateScale: number, capacity: number): string {
  const n = (v: number) => v.toFixed(5);
  const dir = [wind[0] / caps.wind, wind[1] / caps.wind];
  const strength = (caps.wind / 20) ** 2;
  return /* wgsl */ `
  // Whitecaps: high on a crest, moving downwind, with air above.
  if (airAt(c + vec3i(0, 1, 0))) {
    let wdir = vec2f(${n(dir[0]!)}, ${n(dir[1]!)});
    let rise = clamp((x.y - ${n(caps.level)}) / ${n(caps.amplitude)} - ${n(WHITECAP_RISE[0])}, 0.0, ${n(WHITECAP_RISE[1] - WHITECAP_RISE[0])}) / ${n(WHITECAP_RISE[1] - WHITECAP_RISE[0])};
    let fwd = clamp(dot(u.xz, wdir) / ${n(caps.orbital)} - ${n(WHITECAP_SPEED[0])}, 0.0, ${n(WHITECAP_SPEED[1] - WHITECAP_SPEED[0])}) / ${n(WHITECAP_SPEED[1] - WHITECAP_SPEED[0])};
    let capRate = ${n(WHITECAP_RATE * strength * rateScale)} * rise * rise * fwd * seaCalm(x);
    let capHash = pcgHash(id ^ pcgHash(params.step ^ pcgHash(params.seed ^ 0x27d4eb2fu)));
    let caps = min(u32(floor(capRate * params.dt + rand01(capHash))), ${MAX_EMIT}u);
    for (var k = 0u; k < caps; k = k + 1u) {
      let r = pcgHash(capHash + k * 0x9e3779b9u);
      let spray = rand01(r ^ 0x7f4a7c15u) < ${n(WHITECAP_SPRAY)};
      var p = (vec3f(c) + vec3f(rand01(r), rand01(r ^ 0x68bc21ebu), rand01(r ^ 0x02e5be93u))) * params.dx;
      var v = sampleVelocity(p, 0u);
      var life = ${n(WHITECAP_LIFE)} * (0.5 + rand01(r ^ 0x1b873593u));
      if (spray) {
        // Torn off the top of the crest, into the wind's stream.
        p.y = (f32(c.y) + 1.0 + 0.5 * rand01(r ^ 0x165667b1u)) * params.dx;
        let gust = 0.5 + rand01(r ^ 0x3c6ef372u);
        v = v + vec3f(wdir.x, 0.0, wdir.y) * ${n(WHITECAP_LAUNCH[0] * caps.wind)} * gust + vec3f(0.0, ${n(WHITECAP_LAUNCH[1] * caps.wind)} * gust, 0.0);
        life = ${n(LIFETIME)} * (0.5 + rand01(r ^ 0x1b873593u));
      }
      let slot = atomicAdd(&head[0], 1u) % ${capacity}u;
      positions[slot] = vec4f(p, life);
      velocities[slot] = vec4f(v, select(${WHITEWATER_KIND.FOAM}.0, ${WHITEWATER_KIND.SPRAY}.0, spray));
    }
  }`;
}

function advectSource(cfg: ShaderConfig, capacity: number, tuning: WhitewaterTuning): string {
  const time = Math.sqrt(tuning.scale);
  const [wx, wz] = tuning.wind;
  const windy = wx !== 0 || wz !== 0;
  const wind = `vec3f(${wx.toFixed(4)}, 0.0, ${wz.toFixed(4)})`;
  return `${prelude(cfg)}
@group(0) @binding(1) var<storage, read> gridVel: array<f32>;
@group(0) @binding(2) var<storage, read> cellType: array<u32>;
@group(0) @binding(3) var<storage, read_write> positions: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> velocities: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> sprayList: array<u32>;
@group(0) @binding(6) var<storage, read_write> sprayDraw: array<atomic<u32>>;
${HASH_WGSL}
${SAMPLE_WGSL}
${AIR_NEAR_WGSL}
${LINEAR_ENTRY}
  if (id >= ${capacity}u) { return; }
  let pos4 = positions[id];
  if (pos4.w <= 0.0) { return; }
  var p = pos4.xyz;
  let vel4 = velocities[id];
  var v = vel4.xyz;
  var air = fract(vel4.w) / ${AIR_SCALE};
  var life = pos4.w;
  // a fresh impact sheet's shelter from the wind (IMPACT_MARK): the steps left, and the life under the mark
  var shelter = 0.0;
  if (life > ${(IMPACT_MARK / 2).toFixed(1)}) { let x = life - ${IMPACT_MARK.toFixed(1)}; shelter = floor(x / 4.0); life = x - 4.0 * shelter; }
  let c = cellOf(p);
  var kind = ${WHITEWATER_KIND.SPRAY}u;
  if (liquidAt(c)) { kind = select(${WHITEWATER_KIND.BUBBLE}u, ${WHITEWATER_KIND.FOAM}u, airNeighbours(c) > 0u); }
  let u = sampleVelocity(p, 0u);
  if (kind == ${WHITEWATER_KIND.SPRAY}u) {
    v = v + params.gravity * params.dt;${windy ? `
    if (shelter == 0.0) { v = mix(v, ${wind} + vec3f(0.0, v.y, 0.0), 1.0 - exp(-params.dt / ${SPRAY_WIND_TIME.toFixed(4)})); }` : ""}
    life = life - 0.25 * params.dt;
  } else if (kind == ${WHITEWATER_KIND.FOAM}u) {
    v = u${windy ? ` + ${FOAM_WIND_DRIFT} * ${wind}` : ""};
    life = life - params.dt;
  } else {
    v = mix(v - ${BUOYANCY.toFixed(3)} * params.gravity * params.dt, u, ${DRAG.toFixed(3)});
    life = life - 0.5 * params.dt;
  }
  let isSpray = kind == ${WHITEWATER_KIND.SPRAY}u;
  air = mix(air, select(0.0, 1.0, isSpray), 1.0 - exp(-params.dt / select(${(AIR_TAU_OUT * time).toFixed(4)}, ${(AIR_TAU_IN * time).toFixed(4)}, isSpray)));
  p = p + v * params.dt;
  let q = cellOf(p);
  if (any(p <= vec3f(0.0)) || any(p >= params.domain) || isSolidCell(q) || sceneSink(p)) { life = 0.0; }
  // the shelter counts down (a step in SHELTER_QUANTUM on average) and ends once the particle is in the water
  if (shelter > 0.0) {
    let coin = rand01(pcgHash(id ^ pcgHash(params.step ^ 0x2f8a6c1du)));
    if (!isSpray || coin < params.dt / ${(SHELTER_QUANTUM * time).toFixed(4)}) { shelter = select(0.0, shelter - 1.0, isSpray); }
  }
  positions[id] = vec4f(p, select(life, ${IMPACT_MARK.toFixed(1)} + 4.0 * shelter + life, shelter > 0.0 && life > 0.0));
  velocities[id] = vec4f(v, f32(kind) + ${AIR_SCALE} * clamp(air, 0.0, 0.999));
  // Live spray, and white water that was spray a moment ago, join the renderer's spray list (its indirect draw's
  // instance count): the sprites draw spray, the neural spray anything with air.
  if (life > 0.0 && (kind == ${WHITEWATER_KIND.SPRAY}u || air > 0.05)) { sprayList[atomicAdd(&sprayDraw[1], 1u)] = id; }
}
`;
}

/** Before advect: the spray sprites' indirect draw starts empty (6 vertices, 0 instances). */
const RESET_SPRAY_DRAW = /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> sprayDraw: array<u32>;
@compute @workgroup_size(1)
fn main() {
  sprayDraw[0] = 6u;
  sprayDraw[1] = 0u;
  sprayDraw[2] = 0u;
  sprayDraw[3] = 0u;
}
`;

/** The diffuse particles and their two per-step passes (see the top of this file). */
export class Whitewater {
  readonly capacity: number;
  /** xyz, remaining life in seconds (dead at <= 0). */
  readonly positions: GPUBuffer;
  /** xyz, kind (WHITEWATER_KIND). */
  readonly velocities: GPUBuffer;
  private readonly head: GPUBuffer;
  /** Live spray (ring slots), for the renderer's sprites, and their indirect draw args
   * (vertexCount 6, instanceCount = the list's length): rebuilt by every step's advect. */
  readonly sprayList: GPUBuffer;
  readonly sprayDraw: GPUBuffer;
  private readonly resetSprayDraw: BoundKernel;
  private readonly emit: BoundKernel;
  private readonly advect: BoundKernel;

  constructor(
    device: GPUDevice,
    private readonly pipelines: PipelineCache,
    cfg: ShaderConfig,
    private readonly grid: GridLayout,
    io: { params: GPUBuffer; gridVel: GPUBuffer; cellType: GPUBuffer },
    /** whitewaterTuning of the scene (NO_TUNING: a tank at its own resolution). */
    readonly tuning: WhitewaterTuning = NO_TUNING,
  ) {
    this.capacity = tuning.slots ?? whitewaterCapacity(grid, tuning.scale);
    this.positions = createStorageBuffer(device, this.capacity * 16, 0, "whitewater positions");
    this.velocities = createStorageBuffer(device, this.capacity * 16, 0, "whitewater velocities");
    this.head = createStorageBuffer(device, 4, 0, "whitewater head");
    this.sprayList = createStorageBuffer(device, this.capacity * 4, 0, "spray list");
    this.sprayDraw = createStorageBuffer(device, 16, GPUBufferUsage.INDIRECT, "spray draw");
    this.resetSprayDraw = pipelines.bind(pipelines.getPipeline("reset spray draw", RESET_SPRAY_DRAW), [this.sprayDraw], "reset spray draw");
    const bind = (key: string, source: string, buffers: GPUBuffer[]) => pipelines.bind(pipelines.getPipeline(key, source), [io.params, ...buffers], key);
    const key = `${this.capacity} ${tuning.refinement} ${tuning.scale} ${tuning.wind}`;
    this.emit = bind(`whitewater emit ${key}`, emitSource(cfg, this.capacity, tuning), [io.gridVel, io.cellType, this.positions, this.velocities, this.head]);
    this.advect = bind(`whitewater advect ${key}`, advectSource(cfg, this.capacity, tuning), [io.gridVel, io.cellType, this.positions, this.velocities, this.sprayList, this.sprayDraw]);
  }

  /** After the step's projection: move the existing particles, then emit new ones. */
  encode(pass: GPUComputePassEncoder): void {
    this.pipelines.run(pass, this.resetSprayDraw, 1);
    this.pipelines.runLinear(pass, this.advect, this.capacity, WG);
    this.pipelines.runLinear(pass, this.emit, this.grid.numCells, WG);
  }

  get stateBuffers(): GPUBuffer[] {
    return [this.positions, this.velocities, this.head, this.sprayList, this.sprayDraw];
  }

  destroy(): void {
    for (const b of this.stateBuffers) b.destroy();
  }
}
