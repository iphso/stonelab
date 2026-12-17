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
export function whitewaterCapacity(grid: GridLayout): number {
  return Math.round(Math.min(4e6, Math.max(2e5, 2e5 * (1 / (32 * grid.dx)) ** 2)));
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

function emitSource(cfg: ShaderConfig, capacity: number, refinement: number): string {
  const vorticityScale = refinement ** VORTICITY_EXPONENT;
  const trappedAir = [TRAPPED_AIR[0] * vorticityScale, TRAPPED_AIR[1] * vorticityScale] as const;
  const rateScale = refinement ** -RATE_EXPONENT;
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
  let energy = ${ramp("0.5 * dot(u, u)", KINETIC)};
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
  let crest = select(0.0, ${ramp("dot(u, normalize(n))", WAVE_CREST)}, dot(n, n) > 0.0);
  // Not in the open sea's relaxation zone (sea.ts seaCalm): its forcing is not breaking.
  let rate = energy * (${(K_TA * rateScale).toFixed(3)} * trapped + ${(K_WC * rateScale).toFixed(3)} * crest) * seaCalm(x);
  let hash = pcgHash(id ^ pcgHash(params.step ^ pcgHash(params.seed ^ 0x5bd1e995u)));
  let count = min(u32(floor(rate * params.dt + rand01(hash))), ${MAX_EMIT}u);
  for (var k = 0u; k < count; k = k + 1u) {
    let r = pcgHash(hash + k * 0x9e3779b9u);
    let p = (vec3f(c) + vec3f(rand01(r), rand01(r ^ 0x68bc21ebu), rand01(r ^ 0x02e5be93u))) * params.dx;
    let life = ${LIFETIME.toFixed(3)} * (0.5 + rand01(r ^ 0x1b873593u));
    let slot = atomicAdd(&head[0], 1u) % ${capacity}u;
    positions[slot] = vec4f(p, life);
    velocities[slot] = vec4f(sampleVelocity(p, 0u), ${WHITEWATER_KIND.FOAM}.0);
  }
}
`;
}

function advectSource(cfg: ShaderConfig, capacity: number): string {
  return `${prelude(cfg)}
@group(0) @binding(1) var<storage, read> gridVel: array<f32>;
@group(0) @binding(2) var<storage, read> cellType: array<u32>;
@group(0) @binding(3) var<storage, read_write> positions: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> velocities: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> sprayList: array<u32>;
@group(0) @binding(6) var<storage, read_write> sprayDraw: array<atomic<u32>>;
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
  let c = cellOf(p);
  var kind = ${WHITEWATER_KIND.SPRAY}u;
  if (liquidAt(c)) { kind = select(${WHITEWATER_KIND.BUBBLE}u, ${WHITEWATER_KIND.FOAM}u, airNeighbours(c) > 0u); }
  let u = sampleVelocity(p, 0u);
  if (kind == ${WHITEWATER_KIND.SPRAY}u) {
    v = v + params.gravity * params.dt;
    life = life - 0.25 * params.dt;
  } else if (kind == ${WHITEWATER_KIND.FOAM}u) {
    v = u;
    life = life - params.dt;
  } else {
    v = mix(v - ${BUOYANCY.toFixed(3)} * params.gravity * params.dt, u, ${DRAG.toFixed(3)});
    life = life - 0.5 * params.dt;
  }
  let isSpray = kind == ${WHITEWATER_KIND.SPRAY}u;
  air = mix(air, select(0.0, 1.0, isSpray), 1.0 - exp(-params.dt / select(${AIR_TAU_OUT}, ${AIR_TAU_IN}, isSpray)));
  p = p + v * params.dt;
  let q = cellOf(p);
  if (any(p <= vec3f(0.0)) || any(p >= params.domain) || isSolidCell(q) || sceneSink(p)) { life = 0.0; }
  positions[id] = vec4f(p, life);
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
    /** whitewaterRefinement of the scene (1: its own resolution). */
    readonly refinement = 1,
  ) {
    this.capacity = whitewaterCapacity(grid);
    this.positions = createStorageBuffer(device, this.capacity * 16, 0, "whitewater positions");
    this.velocities = createStorageBuffer(device, this.capacity * 16, 0, "whitewater velocities");
    this.head = createStorageBuffer(device, 4, 0, "whitewater head");
    this.sprayList = createStorageBuffer(device, this.capacity * 4, 0, "spray list");
    this.sprayDraw = createStorageBuffer(device, 16, GPUBufferUsage.INDIRECT, "spray draw");
    this.resetSprayDraw = pipelines.bind(pipelines.getPipeline("reset spray draw", RESET_SPRAY_DRAW), [this.sprayDraw], "reset spray draw");
    const bind = (key: string, source: string, buffers: GPUBuffer[]) => pipelines.bind(pipelines.getPipeline(key, source), [io.params, ...buffers], key);
    this.emit = bind(`whitewater emit ${this.capacity} ${refinement}`, emitSource(cfg, this.capacity, refinement), [io.gridVel, io.cellType, this.positions, this.velocities, this.head]);
    this.advect = bind(`whitewater advect ${this.capacity}`, advectSource(cfg, this.capacity), [io.gridVel, io.cellType, this.positions, this.velocities, this.sprayList, this.sprayDraw]);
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
