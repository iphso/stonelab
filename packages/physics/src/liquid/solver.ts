import {
  createStorageBuffer,
  GpuReduction,
  GridPoissonSolver,
  POISSON_SCALAR,
  type Preconditioner,
  PassSequence,
  PipelineCache,
  readBuffers,
  ReadbackPool,
  StagedWrites,
  type TimestampProfiler,
  type PassSequenceTiming,
  type BoundKernel,
  type BoundReduction,
} from "webgpu-compute-kit";
import { SCALAR, SIM_PARAMS, type SimParamValues } from "./params.js";
import { NarrowBand, NB_COUNT } from "./narrowband.js";
import { TiledP2G } from "./p2g.js";
import { ParticleTiles, stagedFacesWgsl, TILE_FACES_WGSL, TILE_WGSL, tileListWgsl } from "./particle-tiles.js";
import { LiquidRegion } from "./region.js";
import { capillaryStep, chooseStep, gridLayout, liquidWgsl, PARTICLES_PER_CELL, solidOf, type GridLayout, type Scene } from "./scene.js";
import { estimateParticles, runSeeding, seedingPhases, type Seeding } from "./seeding.js";
import {
  aperturesSource,
  classifySource,
  extrapolateSource,
  g2pAdvectSource,
  G2P_TILE_WG,
  initialVelocitySource,
  normalizeSource,
  p2gSource,
  tensionApplySource,
  tensionCurvatureSource,
  tensionNormalSource,
  tensionPhiSource,
  tensionSmoothSource,
  projectSource,
  advectAirSource,
  volumeCorrectionSource,
  airShiftSource,
  WG,
  type ShaderConfig,
  openSides,
  prelude,
} from "./shaders.js";
import { referenceMass } from "./stflip.js";
import { BODY_VEC4, BodyCoupling, bodiesWgsl, type BodyState } from "./bodies.js";
import { solidStatics } from "./solids.js";
import { createSeaDeparture, seaDepartureWgsl, seaRelaxWgsl, seaSides, withSeaDeparture } from "./sea.js";
import { oceanOf, wrapOrigin } from "./ocean.js";
import { WindowShift } from "./roam.js";
import { Whitewater, whitewaterTuning } from "./whitewater.js";
import {
  airAdvectSource,
  cellClosureSource,
  cellFractionSource,
  DEFAULT_UNIFLUIDS,
  dispersedSource,
  faceSolveSource,
  projectSource as uniFluidsProjectSource,
  airBandSource,
  RESET_SPRAY_DRAW_WGSL,
  type UniFluidsParams,
} from "./unifluids.js";

export interface SolverSettings {
  /** CG iterations encoded per step: the cap, when adaptivePressure is on. */
  pressureIterations: number;
  /** Size each solve from the last one: encode the iterations it actually needed (read back
   * without blocking, like the max speed) plus PRESSURE_MARGIN, up to pressureIterations.
   * Converged iterations still cost a full iteration of GPU time, and measured real solves
   * converge well short of the cap (dam break ~10-12 of 20, glugging 12-16 of 30, a still
   * pool 4-6 of 20). */
  adaptivePressure: boolean;
  /** The pressure solve stops once r.z has dropped by this factor (webgpu-compute-kit's
   * relativeRz; the residual drops by about its square root). 1e-6 (residual ~1e-3) against
   * the kit's 1e-10: ~35% fewer iterations (dam break 11.4 -> 7.1 per solve, glugging 14.1 ->
   * 7.9), with bulk density, a still pool's max speed and glugging's drain rate unchanged over
   * 4-6 s, and no visible difference. */
  pressureTolerance: number;
  preconditioner: Preconditioner;
  /** Run the pressure solve and velocity extrapolation only near the liquid (tiles holding
   * liquid; webgpu-compute-kit's sparse solve, and region.ts). Free-surface scenes of at least
   * SPARSE_MIN_CELLS cells only: in a two-phase scene every cell is an unknown. The pressure
   * solve goes sparse only with the multigrid preconditioner. */
  sparseGrid: boolean;
  /** webgpu-compute-kit's GridPoissonOptions.smoother (default: the kit's). For A/B runs. */
  pressureSmoother?: "jacobi" | "rbgs";
  /** webgpu-compute-kit's GridPoissonOptions.fusion (default: the kit's). For A/B runs. */
  pressureFusion?: string;
  /** webgpu-compute-kit's GridPoissonOptions.omega (default: the kit's). For A/B runs. */
  pressureOmega?: number;
  /** webgpu-compute-kit's GridPoissonOptions.tailCells (default: the kit's). For A/B runs. */
  pressureTail?: number;
  /** webgpu-compute-kit's GridPoissonOptions.tailWorkgroupSize (default: the kit's). For A/B runs. */
  pressureTailWorkgroup?: number;
  /** Particle-to-grid scheme: "tiled" (p2g.ts: bucketed by tile, summed in workgroup memory)
   * or "atomic" (p2gSource: every deposit a global atomic). Bit-identical grids. */
  p2g: "tiled" | "atomic";
  /** Grid-to-particle scheme: "tiled" (per particle tile, from a staged copy of its faces;
   * needs p2g "tiled") or "particle" (one invocation per particle). Bit-identical. */
  g2p: "tiled" | "particle";
  /** Narrow-band FLIP (narrowband.ts): keep particles only within this many cells of the air
   * and carry deeper liquid on the grid. 0 = full FLIP; unset = NARROW_BAND_DEFAULT on grids
   * of NARROW_BAND_MIN_CELLS or more. Free-surface scenes with p2g "tiled" only (ignored
   * otherwise). */
  narrowBand?: number;
  /** PIC/FLIP blend; the paper uses 0.98. */
  flipRatio: number;
  /** eta_phi in Eq. 13 (paper default 0.5). */
  etaPhi: number;
  /** Global jitter strength gamma (paper default 1). */
  jitter: number;
  maxSubsteps: number;
  /** Volume-drift correction gain per step (0 disables; a Tide extension, not in the paper). */
  densityCorrection: number;
  /** Seed for the jitter hash; omit for a random one. Benchmarks fix it so runs match. */
  seed?: number;
  /** Surface tension sigma / rho_liquid in m^3/s^2 (0 = none; a Tide extension, see
   * shaders.ts). Omitted: the scene's own value, else DEFAULT_SURFACE_TENSION. Real water is
   * 7.3e-5, which at these cell sizes (1-3 cm) has no visible effect: what shows is tension
   * strong enough to matter at the grid scale, i.e. a capillary length sqrt(sigma / g) of
   * about a cell. Steps are capped at the capillary limit (scene.ts capillaryStep). */
  surfaceTension?: number;
  /** An offline render's simulation: no spare particle room for dropped water, and surface
   * tension fixed at its starting value (no scratch buffers when that is 0). */
  offline?: boolean;
  /** White water (whitewater.ts): spray, foam and bubbles. Default on; free-surface scenes
   * only. `whitewaterActive` turns it off and on while running. */
  whitewater?: boolean;
  /** Two-phase scenes (scene.airDensity): air and water as two fluids coupled by drag
   * ("unifluids", the default: unifluids.ts) or as one density-weighted mixture velocity
   * ("mixture", the infinite-drag limit; kept for comparison). */
  twoPhaseModel?: "unifluids" | "mixture";
  /** The two-fluid closure's parameters, over DEFAULT_UNIFLUIDS. */
  uniFluids?: Partial<UniFluidsParams>;
}

export const DEFAULT_SURFACE_TENSION = 0;

/** Below this many cells the sparse grid doesn't pay: building the tile lists costs about
 * what skipping the empty tiles saves. Measured on the dam break (frame ms, dense -> sparse):
 * 32 cells/m (105k cells) ~+2%, 48 (357k) 2.72 -> 2.55, 64 4.54 -> 4.04, 80 15.67 -> 12.60,
 * 96 40.9 -> 28.4, 112 78.6 -> 47.7. */
export const SPARSE_MIN_CELLS = 1 << 18;
/** Narrow band by default from here (bench:ab, narrow band vs full FLIP: pool 96/m step
 * 0.69x and render 0.40x, dam break 80/m step 1.02x and render 0.65x, at 2.5x fewer
 * particles; dam break 48/m step 1.09x -- small grids keep full FLIP). */
export const NARROW_BAND_MIN_CELLS = 1 << 20;
export const NARROW_BAND_DEFAULT = 3;

/** The narrow band's width for a scene and settings (0: full FLIP; see narrowBand). */
export function narrowBandWidth(scene: Scene, grid: GridLayout, settings: SolverSettings): number {
  if (scene.airDensity !== undefined || settings.p2g !== "tiled") return 0;
  // A roaming tank fills the strip it moves into through the narrow band (roam.ts).
  const auto = grid.numCells >= NARROW_BAND_MIN_CELLS || scene.sea?.roam ? NARROW_BAND_DEFAULT : 0;
  return Math.max(0, Math.round(settings.narrowBand ?? auto));
}

export const DEFAULT_SETTINGS: SolverSettings = {
  pressureIterations: 20,
  adaptivePressure: true,
  preconditioner: "multigrid",
  flipRatio: 0.98,
  etaPhi: 0.5,
  jitter: 1,
  maxSubsteps: 24,
  densityCorrection: 0.1,
  pressureTolerance: 1e-6,
  sparseGrid: true,
  p2g: "tiled",
  g2p: "tiled",
};

export interface SolverSnapshot {
  buffers: GPUBuffer[];
  simTime: number;
  stepCount: number;
  lastDt: number;
  maxSpeed: number;
  numParticles: number;
  pressureBudget: number;
  gravity: [number, number, number];
  seaOrigin: [number, number];
}

/** FlipSolver.saveState's record: the state buffers' bytes in stateBuffers' order, and the CPU side. */
export interface SavedSolverState {
  version: 1;
  scene: string;
  dims: number[];
  cpu: { simTime: number; stepCount: number; lastDt: number; maxSpeed: number; numParticles: number; pressureBudget: number; whitewaterActive: boolean; gravity: [number, number, number]; seaOrigin: [number, number] };
  bodies: BodyState | null;
  buffers: Uint8Array[];
}

/** Room for particles added while running (dropped blobs): about 26 fist-sized balls at 32
 * cells per meter, scaled with particle density at other resolutions but at most
 * SPAWN_SHARE of the rest of the room (see the constructor). */
export const SPAWN_CAPACITY = 250_000;
export const SPAWN_SHARE = 0.25;
/** Narrow band: particle capacity as a multiple of the band's seeded count (see the solver's
 * constructor). Measured peaks (npm run peaks): the dam break's band grows 4.15x (80
 * cells/m) to 4.55x (96/m) as the column collapses, ~1.9 s in; a still pool stays at 1x.
 * Should it fill, release waits: the mass stays on the grid. (Was 8, and every particle-sized
 * buffer -- positions, velocities, splat shapes, sort lists -- was sized from it.) */
export const BAND_HEADROOM = 6;

/**
 * One particle-sized buffer shared by work that never overlaps in queue order, instead of a
 * buffer each (resource aliasing, as frame-graph renderers do): the narrow band's compaction
 * scratch, used inside a step (and by `spawn`'s own submit), and the renderer's drawn
 * positions and splat shapes (anisotropy.ts), used inside a render. Each range is [bytes per
 * particle before it, bytes per particle in it]. Nothing in it outlives the step or render
 * that wrote it.
 */
export const TRANSIENT = {
  BYTES: 48,
  NB_SCRATCH_POS: [0, 16],
  NB_SCRATCH_VEL: [16, 16],
  DRAWN: [0, 16],
  SHAPES: [16, 32],
} as const;

/**
 * The solver's largest single bindings, in bytes: WebGPU binds at most
 * maxStorageBufferBindingSize of a buffer at once (2 GiB - 4 on Dawn/Vulkan here, however much
 * memory the GPU has), and these are the buffers that reach it first as a sim grows. At 8 bytes
 * a face (two face fields each: [new | pre-force] velocities, mass | momentum, valid flags) the
 * face buffers stop a grid at ~89M cells; the particles stop at 134M (16-byte positions and
 * velocities) or 67M with the renderer's 32-byte splat shapes in the transient buffer. On a
 * 32 GB GPU the dam break in full FLIP (173 B a cell + 88 B a particle slot, ~1.7 particles a
 * cell) runs out of memory at about the same size; a scene mostly air (the narrow band, a tall
 * domain) meets the face limit first, at ~16 GB. Past it: split each face field into its own
 * buffers (P-4's next step), or a sparse brick pool.
 */
export function largestBindings(grid: GridLayout, capacity: number, tension: boolean): { label: string; bytes: number }[] {
  return [
    { label: "face fields (gridVel, accum, valid: 2 x 4 bytes a face)", bytes: 2 * grid.numFaces * 4 },
    { label: "particle positions and velocities (16 bytes each)", bytes: capacity * 16 },
    { label: "transient particles' splat shapes (32 bytes a particle)", bytes: capacity * TRANSIENT.SHAPES[1] },
    { label: "surface normals (16 bytes a cell)", bytes: tension ? grid.numCells * 16 : 0 },
  ];
}

/** Adaptive pressure solve: extra iterations over what the previous solve needed, and the
 * fewest ever encoded. */
export const PRESSURE_MARGIN = 3;
export const PRESSURE_MIN_ITERATIONS = 4;

/** Live stepping (advanceFrame): the speed steps are sized from falls back to the measured
 * one with this time constant (s) -- it rises at once. A speed hovering at a step-count
 * boundary would otherwise flip the frame between 1 and 2 steps, doubling and halving its
 * GPU time from one frame to the next (visible as stutter). */
const PACING_SPEED_DECAY = 0.5;

/** Velocity-extrapolation layers: particles can move up to 2*dt*v (Eq. 11's clamp), i.e.
 * twice the step's CFL number in cells, so extrapolation has to reach that far outside the
 * liquid (+2: interpolation stencils and the face a particle starts next to). */
function extrapolationLayers(cfl: number): number {
  return Math.min(24, Math.ceil(2 * cfl) + 2);
}

/** The step's CFL number is estimated from a max speed one or two frames stale, so pad it
 * for motion that sped up since (a grab, a drop, a shake). */
const CFL_ESTIMATE_GAIN = 1.5;
const CFL_ESTIMATE_PAD = 0.5;

/** ST-FLIP (Braun et al. 2026) on a MAC grid, entirely GPU-resident. One `step` encodes
 * Algorithm 1's full loop body into a single command buffer: 4D P2G, slab-collapsed
 * normalization + phase field, PPE build, a warm-started multigrid-preconditioned CG pressure solve whose
 * scalars never leave the GPU, projection, extrapolation, and jittered-time G2P/advection.
 * The only readback is an occasional, non-blocking max-speed read for the adaptive step. */
/** advanceFrameExact: the most one step may grow over the last (see there). */
const MAX_STEP_GROWTH = 1.5;

export class FlipSolver {
  readonly grid: GridLayout;
  /** Live particle count (grows when water is added with `spawn`). */
  numParticles: number;
  /** Particle buffer capacity: the seeded count plus room for `spawn` (a multiple of 16, so
   * TRANSIENT ranges start 256-byte aligned). */
  readonly capacity: number;
  /** Particle-sized scratch for work that never overlaps in queue order (see TRANSIENT). */
  private readonly transient: GPUBuffer;
  /** Body acceleration in m/s^2, read every step -- gravity, plus whatever sideways "shake"
   * the app layers on. */
  gravity: [number, number, number];
  /** Interactive hand force (see g2pAdvectSource). `strength` is the per-step blend toward
   * `velocity` at the hand's centre; 0 turns it off. */
  hand = { position: [0, 0, 0] as [number, number, number], velocity: [0, 0, 0] as [number, number, number], radius: 0.15, strength: 0 };
  readonly positions: GPUBuffer;
  readonly velocities: GPUBuffer;
  /** [new face velocities | pre-force face velocities], numFaces each. */
  readonly gridVel: GPUBuffer;
  readonly facePhi: GPUBuffer;
  /** Each face's open fraction, from the solids (computed once, aperturesSource; round moving
   * bodies, again every step). */
  private readonly apertures: GPUBuffer;
  /** Moving rigid bodies (scene.bodies; bodies.ts), or null. */
  readonly bodies: BodyCoupling | null;
  readonly cellType: GPUBuffer;

  simTime = 0;
  /** Where in the sea the tank is (m, x and z): moved by shiftWindow, as the tank roams. */
  seaOrigin: [number, number] = [0, 0];
  /** A roaming tank's shift passes (scene.sea.roam), else null. */
  private windowShift: WindowShift | null = null;
  /** A roaming tank's view of the wakes round it: their departure from the swell over its
   * footprint (sea.ts createSeaDeparture), which its wave generation relaxes towards. The
   * wakes write it (null: not a roaming tank). */
  readonly seaDeparture: GPUTexture | null;
  stepCount = 0;
  lastDt = 0;
  /** Latest max particle speed read back from the GPU (one or more steps stale, as in the
   * paper's MaxVelocity() -- which also can only use the previous step's value). */
  maxSpeed = 0;
  /** advanceFrame's speed for sizing steps: maxSpeed, held at recent peaks (PACING_SPEED_DECAY). */
  private pacingSpeed = 0;
  private pacingSpeedAt = 0;
  /** Adaptive pressure solve: iterations the latest read-back solve needed, and the count
   * the next solve will encode. */
  pressureIterationsUsed = 0;
  pressureBudget: number;
  /** Surface tension sigma / rho_liquid (m^3/s^2); may be changed while running. */
  surfaceTension: number;

  private readonly device: GPUDevice;
  private readonly pipelines: PipelineCache;
  /** Per-step uniforms (binding 0 of every kernel built on shaders.ts's prelude()). */
  readonly paramsBuffer: GPUBuffer;
  private readonly paramScratch = new ArrayBuffer(SIM_PARAMS.byteSize);
  private readonly accum: GPUBuffer;
  private readonly valid: GPUBuffer;
  /** Pressure-solve right-hand side and solution (warm-started from the previous step). */
  private readonly rhs: GPUBuffer;
  readonly pressureField: GPUBuffer;
  private readonly scalars: GPUBuffer;
  private readonly baseParams: Omit<SimParamValues, "dt" | "dtPrev" | "step" | "numParticles" | "gravity" | "hand" | "handVel" | "handRadius" | "handStrength" | "time" | "seaOrigin">;
  private readonly seed: number;
  private readonly layers: number;
  /** Scene-specific WGSL configuration (solids, two-phase); other passes that build on
   * shaders.ts's prelude (the renderer's splat) must use the same one. */
  readonly shaderConfig: ShaderConfig;
  /** Surface tension scratch: [cell phi | curvature | smoothed phi] and vec4 normals. */
  private readonly tensionField: GPUBuffer;
  private readonly tensionNormals: GPUBuffer;
  /** False for an offline run built without surface tension: no scratch, and it stays off. */
  private readonly tensionEnabled: boolean;
  private readonly correctionShift: GPUBuffer;
  /** Two-phase only: the air's grid velocity. Mixture: self-advected from the mixture
   * (advectAirSource). Two fluids: the air's own, projected (unifluids.ts). */
  readonly airVel: GPUBuffer | null;
  /** Two fluids only (unifluids.ts): each particle's submerged fraction phi_q after the last
   * step -- spray (dispersed) below uniFluidsParams.phiUR. */
  readonly particlePhi: GPUBuffer | null;
  /** Two fluids: the dispersed particles (spray) as an indirect draw's instance list -- 6
   * vertices, `draw[1]` instances, `list` the particle indices -- refreshed every step. */
  readonly liquidSpray: { list: GPUBuffer; draw: GPUBuffer } | null;
  /** The two-fluid closure's parameters (null: not a two-fluid scene). */
  readonly uniFluidsParams: UniFluidsParams | null;
  /** Two fluids: per-step scratch (unifluids.ts). */
  private readonly uf: {
    airAdv: GPUBuffer;
    faceFrac: GPUBuffer;
    coef: GPUBuffer;
    cellFrac: GPUBuffer;
    dispersedCells: GPUBuffer;
    closure: GPUBuffer;
    slip: GPUBuffer;
    /** The air band's mask (1: air simulated) and the dilation's scratch; null: no band. */
    airBand: [GPUBuffer, GPUBuffer] | null;
    kernels: { resetSpray: BoundKernel; cellFraction: BoundKernel; airBand: BoundKernel[]; dispersed: BoundKernel; closure: BoundKernel; faceSolve: BoundKernel };
  } | null;
  /** Spray, foam and bubbles (whitewater.ts), or null when off at construction. */
  readonly whitewater: Whitewater | null;
  /** Whether the step runs the white water (when there is one); may change while running. */
  whitewaterActive = true;

  private readonly kernels: {
    p2g: BoundKernel;
    normalize: BoundKernel;
    extrapolateOld: [BoundKernel, BoundKernel];
    extrapolateNew: [BoundKernel, BoundKernel];
    classify: BoundKernel;
    project: BoundKernel;
    g2pAdvect: BoundKernel;
    advectAir: BoundKernel | null;
    volumeCorrection: BoundKernel;
    /** Two-phase only: the air side of the volume correction's pairs. */
    airShift: BoundKernel | null;
    tension: BoundKernel[];
    tensionApply: BoundKernel;
  };
  /** The liquid's neighbourhood as a tile list (see region.ts), when settings.sparseGrid
   * applies; null runs the face passes over the whole grid. */
  private readonly region: LiquidRegion | null;
  /** Particles bucketed by tile (with p2g "tiled"): rebuilt by every step's P2G, and by the
   * renderer's splat from the positions it draws. */
  readonly particleTiles: ParticleTiles | null;
  /** Narrow-band FLIP state (null: every liquid cell has particles). */
  readonly nb: NarrowBand | null;
  private readonly tiledP2G: TiledP2G | null;
  /** G2P as one workgroup per particle tile, sampling a staged copy of the tile's faces
   * (with p2g "tiled"; see particle-tiles.ts stagedFacesWgsl). */
  private readonly tiledG2P: BoundKernel | null;
  private readonly maxSpeedReduction: BoundReduction;
  /** The pressure solve (webgpu-compute-kit's multigrid-preconditioned CG). */
  readonly pressure: GridPoissonSolver;
  /** Per-face pressure-solve coefficients beta (written by normalize, Eq. 15). */
  readonly faceBeta: GPUBuffer;
  /** The max-speed read in flight (see refreshMaxSpeed), if any. */
  private pendingRead: Promise<void> | null = null;
  /** Per-step uniforms (params, the region's reach), written where each step begins in the
   * command stream: a frame of steps is one submit (see advanceFrame). */
  private readonly staged: StagedWrites;
  /** The per-frame reads' staging buffers, reused. */
  private readonly readback: ReadbackPool;

  constructor(
    device: GPUDevice,
    readonly scene: Scene,
    readonly settings: SolverSettings = DEFAULT_SETTINGS,
    /** The starting particles, if already computed (seeding.ts; buildSimulation does, in
     * phases). Omitted: seeded here. */
    seeding?: Seeding,
  ) {
    this.device = device;
    this.staged = new StagedWrites(device, 4096, "step uniforms");
    this.readback = new ReadbackPool(device, "solver readback");
    this.seed = settings.seed ?? (Math.random() * 0xffffffff) >>> 0;
    this.pressureBudget = settings.pressureIterations;
    this.surfaceTension = settings.surfaceTension ?? scene.surfaceTension ?? DEFAULT_SURFACE_TENSION;
    this.pipelines = new PipelineCache(device);
    const grid = (this.grid = gridLayout(scene));
    // The most any step needs (the adaptive step keeps CFL <= target); steps usually need fewer.
    this.layers = extrapolationLayers(scene.targetCfl);
    const twoPhase = scene.airDensity !== undefined;
    const twoFluids = twoPhase && (settings.twoPhaseModel ?? "unifluids") === "unifluids";
    if (twoPhase && !twoFluids && openSides(scene.open)) throw new Error(`${scene.name}: open sides need a free surface or the two-fluid model`);
    if (!twoFluids && scene.open?.y1) throw new Error(`${scene.name}: an open lid needs the two-fluid model`);
    this.uniFluidsParams = twoFluids ? { ...DEFAULT_UNIFLUIDS, ...settings.uniFluids } : null;
    const band = narrowBandWidth(scene, grid, settings);
    // A roaming tank's wave generation relaxes towards the wakes round it too (wakes.ts).
    this.seaDeparture = scene.sea?.roam && scene.sea.waves ? createSeaDeparture(device, grid.nx, grid.nz) : null;
    const departure = this.seaDeparture ? { dx: grid.dx, dims: [grid.nx, grid.nz] as [number, number] } : null;
    const cfg: ShaderConfig = (this.shaderConfig = { solidWgsl: solidOf(scene)?.wgsl, sinkWgsl: scene.sink?.wgsl, twoPhase, narrowBand: band > 0, open: openSides(scene.open), seaSides: seaSides(scene.sea), seaWgsl: scene.sea ? seaRelaxWgsl(oceanOf(scene.sea, scene.gravity, grid.dx), seaSides(scene.sea), [grid.nx * grid.dx, grid.nz * grid.dx]) : undefined, seaDepartureWgsl: departure ? seaDepartureWgsl(departure) : undefined, uniFluids: this.uniFluidsParams ? { ...this.uniFluidsParams, particleRadius: Math.cbrt(3 / (4 * Math.PI * PARTICLES_PER_CELL)) * grid.dx, airBand: openSides(scene.open) ? Math.max(0, Math.round(this.uniFluidsParams.airBand)) : 0 } : undefined, ...(scene.bodies?.length ? { bodies: { count: scene.bodies.length, wgsl: bodiesWgsl(scene.bodies) } } : {}), ...(scene.speedLimit ? { speedLimit: scene.speedLimit } : {}) });
    if (scene.bodies?.length && cfg.twoPhase) throw new Error(`${scene.name}: moving bodies need a free surface`);
    const departureView = this.seaDeparture?.createView() ?? null;

    // Full FLIP seeds on the CPU (seeding.ts), exactly. The narrow band seeds on the GPU
    // (NarrowBand.seed, below): its grids are the big ones, where passes over every cell in JS
    // took most of a minute; its buffers are sized from a coarse estimate instead.
    const cpuSeeding = band > 0 ? null : (seeding ?? runSeeding(seedingPhases(scene, grid)));
    this.numParticles = cpuSeeding ? cpuSeeding.positions.length / 4 : 0;
    // Narrow band: room for the band to grow (a collapsing column's surface does, several
    // times over), never past the whole liquid as particles.
    const estimate = band > 0 ? estimateParticles(scene, grid, band) : null;
    const particleRoom = estimate ? Math.round(Math.min(estimate.full, (scene.bandHeadroom ?? BAND_HEADROOM) * estimate.band)) : this.numParticles;
    // A ball holds (1 / dx)^3 times as many particles at finer cells; capped at a share of the
    // rest of the room, so fine grids do not reserve gigabytes for drops (fewer of them fit).
    const spawnRoom = settings.offline
      ? 0
      : Math.round(Math.min(Math.max(SPAWN_CAPACITY * (1 / (32 * grid.dx)) ** 3, SPAWN_CAPACITY), Math.max(SPAWN_SHARE * particleRoom, SPAWN_CAPACITY)));
    this.capacity = Math.ceil((particleRoom + spawnRoom) / 16) * 16;
    // A binding past the device's limit fails validation mid-step with a message that names no
    // size: say which one, and how big, before allocating anything.
    const bindingLimit = device.limits.maxStorageBufferBindingSize;
    const tooBig = largestBindings(grid, this.capacity, !settings.offline || (settings.surfaceTension ?? scene.surfaceTension ?? DEFAULT_SURFACE_TENSION) > 0).filter((b) => b.bytes > bindingLimit);
    if (tooBig.length)
      throw new Error(
        `${scene.name} at ${scene.cellsPerMeter} cells/m (${grid.numCells.toLocaleString()} cells, ${this.capacity.toLocaleString()} particle slots) needs bindings past this device's ` +
          `${(bindingLimit / 2 ** 30).toFixed(2)} GiB maxStorageBufferBindingSize: ${tooBig.map((b) => `${b.label} ${(b.bytes / 2 ** 30).toFixed(2)} GiB`).join("; ")}`,
      );
    this.transient = createStorageBuffer(device, this.capacity * TRANSIENT.BYTES, 0, "transient particles");
    this.gravity = [0, -scene.gravity, 0];
    // VERTEX lets a renderer draw straight from the particle buffer if it wants to. The tail
    // beyond numParticles stays zero (so it never raises the max-speed reduction).
    this.positions = createStorageBuffer(device, this.capacity * 16, GPUBufferUsage.VERTEX, "positions");
    this.velocities = createStorageBuffer(device, this.capacity * 16, 0, "velocities");
    if (cpuSeeding) {
      device.queue.writeBuffer(this.positions, 0, cpuSeeding.positions as unknown as Float32Array<ArrayBuffer>);
      device.queue.writeBuffer(this.velocities, 0, cpuSeeding.velocities as unknown as Float32Array<ArrayBuffer>);
    }
    this.accum = createStorageBuffer(device, 2 * grid.numFaces * 4, 0, "accum");
    this.gridVel = createStorageBuffer(device, 2 * grid.numFaces * 4, 0, "gridVel");
    this.facePhi = createStorageBuffer(device, grid.numFaces * 4, 0, "facePhi");
    this.faceBeta = createStorageBuffer(device, grid.numFaces * 4, 0, "faceBeta");
    this.valid = createStorageBuffer(device, 2 * grid.numFaces * 4, 0, "valid");
    this.airVel = cfg.twoPhase ? createStorageBuffer(device, grid.numFaces * 4, 0, "airVel") : null;
    this.particlePhi = twoFluids ? createStorageBuffer(device, this.capacity * 4, 0, "particle phi") : null;
    if (this.particlePhi) device.queue.writeBuffer(this.particlePhi, 0, new Float32Array(this.capacity).fill(1));
    this.liquidSpray = twoFluids
      ? { list: createStorageBuffer(device, this.capacity * 4, 0, "spray list"), draw: createStorageBuffer(device, 16, GPUBufferUsage.INDIRECT, "spray draw") }
      : null;
    this.cellType = createStorageBuffer(device, grid.numCells * 4, 0, "cellType");
    this.rhs = createStorageBuffer(device, grid.numCells * 4, 0, "pressure rhs");
    this.pressureField = createStorageBuffer(device, grid.numCells * 4, 0, "pressure");
    this.scalars = createStorageBuffer(device, SCALAR.COUNT * 4, 0, "scalars");
    // Offline runs keep their starting tension, so without any they skip its scratch (28 bytes
    // a cell): the passes never run.
    this.tensionEnabled = !settings.offline || this.surfaceTension > 0;
    const tensionCells = this.tensionEnabled ? grid.numCells : 1;
    this.tensionField = createStorageBuffer(device, 3 * tensionCells * 4, 0, "surface tension");
    this.tensionNormals = createStorageBuffer(device, tensionCells * 16, 0, "surface normals");
    this.correctionShift = createStorageBuffer(device, grid.numCells * 4, 0, "volume correction shift");
    this.apertures = createStorageBuffer(device, grid.numFaces * 4, 0, "apertures");

    this.baseParams = {
      dims: [grid.nx, grid.ny, grid.nz],
      domain: [grid.nx * grid.dx, grid.ny * grid.dx, grid.nz * grid.dx],
      dx: grid.dx,
      invDx: 1 / grid.dx,
      flipRatio: settings.flipRatio,
      etaM0: settings.etaPhi * referenceMass(PARTICLES_PER_CELL),
      rhoFloor: 0.1,
      jitter: settings.jitter,
      seed: this.seed,
      maxSubsteps: settings.maxSubsteps,
      numCells: grid.numCells,
      offV: grid.offV,
      offW: grid.offW,
      numFaces: grid.numFaces,
      massEps: 1e-9,
      airDensity: scene.airDensity ?? 0,
      surfaceTension: 0,
      densityCorrection: settings.densityCorrection,
      m0: referenceMass(PARTICLES_PER_CELL),
    };
    // (COPY_SRC: film sim caches read the step's uniforms back, so a replay draws with them)
    const params = this.packParams(0.01, 0.01);
    // (then the bodies' block: bodies.ts, BODY_VEC4 vec4s each)
    const bodyBytes = (scene.bodies?.length ?? 0) * BODY_VEC4 * 16;
    this.paramsBuffer = device.createBuffer({ size: Math.max(16, Math.ceil(params.byteLength / 16) * 16) + bodyBytes, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, label: "params" });
    device.queue.writeBuffer(this.paramsBuffer, 0, params);

    const pc = this.pipelines;
    const P = this.paramsBuffer;
    this.bodies = scene.bodies?.length
      ? new BodyCoupling(device, pc, scene.bodies, grid, scene.gravity, prelude(cfg), { params: P, apertures: this.apertures, cellType: this.cellType, pressure: this.pressureField, velocity: this.gridVel }, cfg)
      : null;
    if (this.bodies && scene.bodyMaxStep) this.bodies.maxRigidStep = scene.bodyMaxStep;
    if (this.bodies && scene.bodiesHitSolids && scene.solid) this.bodies.world.statics.push(...solidStatics(scene.solid, [0, 0], [grid.nx * grid.dx, grid.nz * grid.dx], 2 * grid.dx));
    if (this.bodies) device.queue.writeBuffer(this.paramsBuffer, SIM_PARAMS.byteSize, this.bodies.pack());
    this.nb =
      band > 0
        ? new NarrowBand(device, pc, cfg, grid, this.capacity, band, this.numParticles, {
            params: P,
            positions: this.positions,
            velocities: this.velocities,
            gridVel: this.gridVel,
            accum: this.accum,
            cellType: this.cellType,
            scratchPos: this.transientRange(TRANSIENT.NB_SCRATCH_POS),
            scratchVel: this.transientRange(TRANSIENT.NB_SCRATCH_VEL),
            seaDeparture: departureView,
          })
        : null;
    if (this.nb) {
      // The grid-carried liquid has no particles to carry its starting velocity: its first
      // deposit (and the released particles) read the grid, so that starts as the scene's.
      if (scene.initialVelocity) {
        const fill = pc.bind(pc.getPipeline("initial velocity", initialVelocitySource(cfg, scene.initialVelocity.wgsl)), [P, this.gridVel], "initial velocity");
        const encoder = device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pc.runLinear(pass, fill, grid.numFaces, WG);
        pass.end();
        device.queue.submit([encoder.finish()]);
      }
      this.nb.seed(liquidWgsl(scene));
      void this.syncParticleCount();
    }
    this.whitewater =
      settings.whitewater === false || twoPhase ? null : new Whitewater(device, pc, cfg, grid, { params: P, gridVel: this.gridVel, cellType: this.cellType }, whitewaterTuning(scene));
    const k = (key: string, source: string, buffers: GPUBuffer[]) => pc.bind(pc.getPipeline(key, source), [P, ...buffers], key);
    // (The kernels relaxing towards the sea read the wakes too.)
    const kSea = (key: string, source: string, buffers: GPUBuffer[]) => pc.bind(pc.getPipeline(key, source), withSeaDeparture([P, ...buffers], departureView), key);
    {
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pc.runLinear(pass, k("apertures", aperturesSource(cfg), [this.apertures]), grid.numFaces, WG);
      pass.end();
      device.queue.submit([encoder.finish()]);
    }
    const ufBuffers = twoFluids
      ? {
          airAdv: createStorageBuffer(device, grid.numFaces * 4, 0, "two fluids: advected air"),
          faceFrac: createStorageBuffer(device, grid.numFaces * 4, 0, "two fluids: face fraction"),
          coef: createStorageBuffer(device, grid.numFaces * 16, 0, "two fluids: face coefficients"),
          cellFrac: createStorageBuffer(device, grid.numCells * 4, 0, "two fluids: cell fraction"),
          dispersedCells: createStorageBuffer(device, grid.numCells * 4, 0, "two fluids: dispersed cells"),
          closure: createStorageBuffer(device, grid.numCells * 16, 0, "two fluids: closure"),
          slip: createStorageBuffer(device, grid.numCells * 16, 0, "two fluids: slip"),
          airBand: cfg.uniFluids!.airBand
            ? ([0, 1].map((i) => createStorageBuffer(device, grid.numCells * 4, 0, `two fluids: air band ${i}`)) as [GPUBuffer, GPUBuffer])
            : null,
        }
      : null;
    this.uf = ufBuffers
      ? {
          ...ufBuffers,
          kernels: {
            resetSpray: pc.bind(pc.getPipeline("two fluids: reset spray draw", RESET_SPRAY_DRAW_WGSL), [this.liquidSpray!.draw], "reset spray draw"),
            cellFraction: k("two fluids: cell fraction", cellFractionSource(cfg), [ufBuffers.faceFrac, this.apertures, ufBuffers.cellFrac]),
            // x: cellFrac -> [0], y: [0] -> [1], z: [1] -> [0] (the mask classify and project read).
            airBand: ufBuffers.airBand
              ? ([0, 1, 2] as const).map((a) => {
                  const [b0, b1] = ufBuffers.airBand!;
                  return k(`two fluids: air band ${"xyz"[a]}`, airBandSource(cfg, a), a === 0 ? [ufBuffers.cellFrac, b0] : a === 1 ? [b0, b1] : [b1, b0]);
                })
              : [],
            dispersed: k("two fluids: dispersed", dispersedSource(cfg), [this.positions, ufBuffers.cellFrac, this.particlePhi!, ufBuffers.dispersedCells, this.liquidSpray!.list, this.liquidSpray!.draw]),
            closure: k("two fluids: closure", cellClosureSource(cfg), [ufBuffers.cellFrac, ufBuffers.dispersedCells, ufBuffers.airAdv, this.gridVel, ufBuffers.closure, ufBuffers.slip]),
            faceSolve: k("two fluids: face solve", faceSolveSource(cfg), [ufBuffers.closure, ufBuffers.slip, ufBuffers.airAdv, ufBuffers.faceFrac, this.apertures, this.gridVel, ufBuffers.coef, this.faceBeta]),
          },
        }
      : null;
    this.kernels = {
      p2g: k("p2g", p2gSource(cfg), [this.positions, this.velocities, this.accum]),
      normalize: k("normalize", normalizeSource(cfg), [
        this.accum,
        this.gridVel,
        this.facePhi,
        this.valid,
        this.faceBeta,
        this.apertures,
        ...(ufBuffers ? [ufBuffers.airAdv, ufBuffers.faceFrac] : this.airVel ? [this.airVel] : []),
      ]),
      advectAir: ufBuffers
        ? k("advect air (two fluids)", airAdvectSource(cfg), [this.airVel!, ufBuffers.airAdv, this.apertures])
        : this.airVel
          ? k("advect air", advectAirSource(cfg), [this.gridVel, this.airVel])
          : null,
      extrapolateOld: [
        k("extrapolate old 0", extrapolateSource(cfg, "old", 0), [this.gridVel, this.valid]),
        k("extrapolate old 1", extrapolateSource(cfg, "old", 1), [this.gridVel, this.valid]),
      ],
      extrapolateNew: [
        k("extrapolate new 0", extrapolateSource(cfg, "new", 0), [this.gridVel, this.valid]),
        k("extrapolate new 1", extrapolateSource(cfg, "new", 1), [this.gridVel, this.valid]),
      ],
      classify: k("classify", classifySource(cfg), [this.facePhi, this.gridVel, this.cellType, this.rhs, this.apertures, ...(ufBuffers ? [this.faceBeta] : []), ...(ufBuffers?.airBand ? [ufBuffers.airBand[0]] : [])]),
      volumeCorrection: k(
        "volume correction",
        volumeCorrectionSource(cfg),
        cfg.twoPhase ? [this.cellType, this.rhs, this.accum, this.correctionShift] : this.nb ? [this.cellType, this.rhs, this.accum, this.nb.virtualCells, this.nb.virtualMass] : [this.cellType, this.rhs, this.accum],
      ),
      airShift: cfg.twoPhase ? k("air shift", airShiftSource(cfg), [this.rhs, this.correctionShift]) : null,
      tension: [
        k("tension phi", tensionPhiSource(cfg), [this.facePhi, this.tensionField]),
        k("tension smooth 0-1", tensionSmoothSource(cfg, 0, 1), [this.tensionField]),
        k("tension smooth 1-2", tensionSmoothSource(cfg, 1, 2), [this.tensionField]),
        k("tension normal", tensionNormalSource(cfg), [this.tensionField, this.tensionNormals]),
        k("tension curvature", tensionCurvatureSource(cfg), [this.tensionNormals, this.tensionField]),
      ],
      tensionApply: k("tension apply", tensionApplySource(cfg), [this.tensionField, this.tensionNormals, this.faceBeta, this.gridVel]),
      project: ufBuffers
        ? k("project (two fluids)", uniFluidsProjectSource(cfg), [ufBuffers.coef, this.pressureField, ufBuffers.faceFrac, this.apertures, this.gridVel, this.airVel!, this.valid, ...(ufBuffers.airBand ? [ufBuffers.airBand[0]] : [])])
        : k("project", projectSource(cfg), [this.faceBeta, this.cellType, this.pressureField, this.gridVel, this.valid, this.apertures]),
      g2pAdvect: kSea("g2p advect", g2pAdvectSource(cfg), [this.positions, this.velocities, this.gridVel, ...(cfg.twoPhase ? [this.facePhi] : [])]),
    };

    // Sparse: the pressure solve visits only tiles holding unknowns, and (free surface) the
    // extrapolation only the liquid's neighbourhood. Two-phase: only with the air band (all
    // of a sealed tank's cells are unknowns), and there is nothing to extrapolate.
    const sparse = settings.sparseGrid && (!cfg.twoPhase || !!cfg.uniFluids?.airBand) && grid.numCells >= SPARSE_MIN_CELLS;
    this.particleTiles = settings.p2g === "tiled" ? new ParticleTiles(pc, device, cfg, [grid.nx, grid.ny, grid.nz], this.capacity, { params: P, positions: this.positions }) : null;
    const tiles = this.particleTiles;
    if (tiles && this.nb) tiles.useIndirect(this.nb.args, this.nb.bucketArgsOffset);
    this.tiledG2P = tiles && settings.g2p === "tiled"
      ? kSea(
          `g2p advect tiled ${tiles.numTiles}`,
          g2pAdvectSource(cfg, {
            numTiles: tiles.numTiles,
            tileWgsl: (first) => `${TILE_WGSL}\n${tileListWgsl(first, tiles.numTiles)}\n${TILE_FACES_WGSL}\n${stagedFacesWgsl(cfg.twoPhase, G2P_TILE_WG)}`,
          }),
          [this.positions, this.velocities, this.gridVel, ...(cfg.twoPhase ? [this.facePhi] : []), ...tiles.lists],
        )
      : null;
    this.tiledP2G = this.particleTiles ? new TiledP2G(pc, cfg, this.particleTiles, { params: P, positions: this.positions, velocities: this.velocities, accum: this.accum }) : null;
    this.region = sparse && !cfg.twoPhase ? new LiquidRegion(device, pc, cfg, [grid.nx, grid.ny, grid.nz], { params: P, accum: this.accum, gridVel: this.gridVel, valid: this.valid }) : null;
    if (scene.sea?.roam) {
      if (!this.nb || !scene.sea.waves || solidOf(scene) || cfg.twoPhase) throw new Error(`${scene.name}: a roaming tank needs waves, the narrow band, a free surface and no solids`);
      const nb = this.nb;
      // accum is cleared at the start of every step: free in between, for the shift's copies.
      this.windowShift = new WindowShift(device, pc, cfg, grid, nb.band, {
        params: P,
        scratch: this.accum,
        positions: this.positions,
        velocities: this.velocities,
        counts: nb.counts,
        capacity: this.capacity,
        whitewater: this.whitewater ? { positions: this.whitewater.positions, capacity: this.whitewater.capacity } : null,
        shifted: [
          { buffer: nb.interior, layout: "cell", copies: 1, fill: "interior" },
          { buffer: nb.virtualCells, layout: "cell", copies: 1, fill: "virtualCells" },
          { buffer: nb.virtualMass, layout: "cell", copies: 1, fill: "virtualMass" },
          { buffer: this.gridVel, layout: "face", copies: 2, fill: "velocity" },
          { buffer: this.cellType, layout: "cell", copies: 1, fill: "copy" },
          { buffer: this.pressureField, layout: "cell", copies: 1, fill: "copy" },
          { buffer: this.facePhi, layout: "face", copies: 1, fill: "copy" },
          { buffer: this.faceBeta, layout: "face", copies: 1, fill: "copy" },
          { buffer: this.valid, layout: "face", copies: 2, fill: "copy" },
        ],
      });
    }

    const speed = new GpuReduction(device, pc, {
      label: "max speed",
      inputs: [{ name: "vel", type: "vec4f" }],
      map: "length(vel[i].xyz)",
      combine: "max",
    });
    this.maxSpeedReduction = speed.bind([this.velocities], this.capacity, this.scalars, SCALAR.MAX_SPEED);

    // Sealed two-phase domains have no p = 0 boundary: the pressure is defined up to a
    // constant, which the solver handles (mean removal) when told the system is singular.
    this.pressure = new GridPoissonSolver(
      device,
      pc,
      [grid.nx, grid.ny, grid.nz],
      { beta: this.faceBeta, flags: this.cellType, rhs: this.rhs, x: this.pressureField },
      {
        preconditioner: settings.preconditioner,
        maxIterations: settings.pressureIterations,
        relativeRz: settings.pressureTolerance,
        singular: cfg.twoPhase && !cfg.open && !(cfg.uniFluids && cfg.sinkWgsl),
        sparse: sparse && settings.preconditioner === "multigrid",
        smoother: settings.pressureSmoother,
        fusion: settings.pressureFusion,
        omega: settings.pressureOmega,
        tailCells: settings.pressureTail,
        tailWorkgroupSize: settings.pressureTailWorkgroup,
        label: "pressure",
      },
    );
  }

  private packParams(dt: number, dtPrev: number): ArrayBuffer {
    SIM_PARAMS.packInto(this.paramScratch, {
      ...this.baseParams,
      dt,
      dtPrev,
      step: this.stepCount >>> 0,
      numParticles: this.numParticles,
      gravity: this.gravity,
      hand: this.hand.position,
      handVel: this.hand.velocity,
      handRadius: this.hand.radius,
      handStrength: this.hand.strength,
      surfaceTension: this.surfaceTension,
      time: this.simTime,
      seaOrigin: wrapOrigin(this.seaOrigin),
    });
    return this.paramScratch;
  }

  /** Appends particles (vec4 positions with time residual in w, vec4 velocities) up to the
   * spare capacity; returns how many were added. Takes effect at the next step (the
   * writes queue ahead of that step's submit). */
  spawn(positions: Float32Array, velocities: Float32Array): number {
    if (this.nb) {
      const added = this.nb.spawn(positions, velocities);
      this.numParticles += added;
      return added;
    }
    const count = Math.min(positions.length / 4, this.capacity - this.numParticles);
    if (count <= 0) return 0;
    const offset = this.numParticles * 16;
    this.device.queue.writeBuffer(this.positions, offset, positions as unknown as Float32Array<ArrayBuffer>, 0, count * 4);
    this.device.queue.writeBuffer(this.velocities, offset, velocities as unknown as Float32Array<ArrayBuffer>, 0, count * 4);
    this.numParticles += count;
    return count;
  }

  /** Advances the simulation by `frameTime` seconds, in as many equal adaptive steps as the
   * target CFL requires (Algorithm 1, lines 4-8) -- but no more than `maxSteps`: past that it
   * advances only as far as `maxSteps` steps reach (slow motion rather than a frame the GPU
   * can't finish in time). Returns the step count. */
  advanceFrame(frameTime: number, maxSteps: number = Infinity): number {
    const speed = this.pacingSpeed;
    const maxDt = Math.min((this.scene.targetCfl * this.grid.dx) / Math.max(speed, 1e-6), this.maxStep());
    let remaining = Math.min(frameTime, maxSteps * maxDt);
    let steps = 0;
    // The first step goes in alone, so the GPU starts on it while the rest are encoded; the
    // rest share one command buffer (each step's uniforms staged where it begins).
    let encoder = this.device.createCommandEncoder({ label: "frame" });
    while (remaining > 1e-9) {
      const dt = chooseStep(remaining, speed, this.scene.targetCfl, this.grid.dx, this.maxStep());
      this.encodeStep(encoder, dt);
      remaining -= dt;
      steps++;
      if (steps === 1 && remaining > 1e-9) {
        this.staged.flush();
        this.device.queue.submit([encoder.finish()]);
        encoder = this.device.createCommandEncoder({ label: "frame" });
      }
    }
    this.staged.flush();
    this.device.queue.submit([encoder.finish()]);
    void this.refreshMaxSpeed();
    return steps;
  }

  /** advanceFrame into the caller's encoder (a host's frame; stack/sim.ts via LiquidSim): the
   * caller calls `afterEncode` before submitting it. Returns the step count. */
  encodeFrame(encoder: GPUCommandEncoder, frameTime: number, maxSteps: number = Infinity): number {
    const speed = this.pacingSpeed;
    const maxDt = Math.min((this.scene.targetCfl * this.grid.dx) / Math.max(speed, 1e-6), this.maxStep());
    let remaining = Math.min(frameTime, maxSteps * maxDt);
    let steps = 0;
    while (remaining > 1e-9) {
      const dt = chooseStep(remaining, speed, this.scene.targetCfl, this.grid.dx, this.maxStep());
      this.encodeStep(encoder, dt);
      remaining -= dt;
      steps++;
    }
    return steps;
  }

  /** Flushes the steps' staged uniforms (before the encoder from encodeFrame is submitted) and
   * starts the max-speed read the next frame's step sizes come from. */
  afterEncode(): void {
    this.staged.flush();
    void this.refreshMaxSpeed();
  }

  /** A new max speed: pacingSpeed follows it up at once and down over PACING_SPEED_DECAY. */
  private setMaxSpeed(speed: number): void {
    this.maxSpeed = speed;
    const decay = Math.exp(-Math.max(this.simTime - this.pacingSpeedAt, 0) / PACING_SPEED_DECAY);
    this.pacingSpeed = Math.max(speed, this.pacingSpeed * decay);
    this.pacingSpeedAt = this.simTime;
  }

  /** advanceFrame for offline rendering, where wall-clock time does not matter: every step
   * waits for the one before it to finish and for its max speed, so each dt meets the target
   * CFL from the current speed (not one a frame or two stale), and no more than one step of
   * GPU work is ever queued. */
  async advanceFrameExact(frameTime: number): Promise<number> {
    let remaining = frameTime;
    let steps = 0;
    while (remaining > 1e-9) {
      await this.pendingRead;
      // Before the first measured speed (maxSpeed starts at 0), bound it by free fall across the
      // domain: without this the first call takes its whole span as one step (a 15 s ocean
      // preroll as a single 15 s step), which blows the sim up and stalls every step after it.
      const speed = this.stepCount === 0 ? Math.max(this.maxSpeed, Math.sqrt(2 * this.scene.gravity * this.scene.domain[1])) : this.maxSpeed;
      // ...and let a step grow at most 1.5x over the last one: the speed is measured after each step, so a
      // scene that starts at rest (the open sea, 0.02 m/s after its first step) would otherwise take the
      // rest of the span as one step before its waves have had a chance to show up in the measurement.
      const grow = this.stepCount === 0 ? Infinity : MAX_STEP_GROWTH * this.lastDt;
      const dt = chooseStep(remaining, speed, this.scene.targetCfl, this.grid.dx, Math.min(this.maxStep(), grow));
      this.step(dt);
      remaining -= dt;
      steps++;
      await this.refreshMaxSpeed();
    }
    return steps;
  }

  /** The largest step apart from the CFL condition: the capillary limit, and the scene's own (Scene.maxStep). */
  maxStep(): number {
    return Math.min(capillaryStep(this.surfaceTension, this.grid.dx, this.scene.airDensity), this.scene.maxStep ?? Infinity);
  }

  /** One ST-FLIP step of size `dt`, in its own submit. */
  step(dt: number, profiler?: TimestampProfiler, timing: PassSequenceTiming = "sections", options: { stopBeforePressure?: boolean } = {}): void {
    const encoder = this.device.createCommandEncoder();
    this.encodeStep(encoder, dt, profiler, timing, options);
    this.staged.flush();
    this.device.queue.submit([encoder.finish()]);
  }

  /** Records one step into `encoder`; the caller flushes `staged` and submits. The step's
   * uniforms (dt, dtPrev, step index, ...) are staged copies into the params buffer at the
   * step's start, not queue.writeBuffer, which lands before the whole submit -- so steps can
   * share a command buffer without each seeing the last one's values. */
  private encodeStep(
    encoder: GPUCommandEncoder,
    dt: number,
    profiler?: TimestampProfiler,
    timing: PassSequenceTiming = "sections",
    options: { stopBeforePressure?: boolean } = {},
  ): void {
    const dtPrev = this.stepCount === 0 ? dt : this.lastDt;
    // The bodies move first (under the water's force of the step before), the water then meets them.
    const bodies = this.bodies;
    if (bodies) bodies.advance(dt, this.scene.gravity);
    this.staged.write(encoder, this.paramsBuffer, 0, this.packParams(dt, dtPrev));
    if (bodies) this.staged.write(encoder, this.paramsBuffer, SIM_PARAMS.byteSize, bodies.pack());

    const { grid, kernels: K, pipelines: pc } = this;
    const faces = grid.numFaces;
    const cells = grid.numCells;
    encoder.clearBuffer(this.accum);
    this.particleTiles?.clear(encoder);
    encoder.clearBuffer(this.correctionShift);
    if (this.uf) encoder.clearBuffer(this.uf.dispersedCells);
    const nb = this.nb;
    nb?.clear(encoder);
    // Only as far as this step can move particles: a still pool needs 4 layers, not 10
    // (each layer is a pass over every face of the grid).
    const cfl = (CFL_ESTIMATE_GAIN * this.maxSpeed * dt) / this.grid.dx + CFL_ESTIMATE_PAD;
    const layers = Math.min(this.layers, extrapolationLayers(cfl));
    const region = this.region;
    // Reach: every face `layers` extrapolation passes can fill, plus a cell.
    region?.stageReach(encoder, this.staged, layers + 1);
    const seq = new PassSequence(encoder, profiler, timing);
    if (nb) nb.encodeStart(encoder, seq, this.stepCount);
    const extrapolate = (velBase: "old" | "new") => (pass: GPUComputePassEncoder) => {
      const kernels = velBase === "old" ? K.extrapolateOld : K.extrapolateNew;
      for (let l = 0; l < layers; l++) {
        if (region) region.extrapolate(pass, velBase, l);
        else pc.runLinear(pass, kernels[l % 2]!, faces, WG);
      }
    };

    if (bodies) seq.section("body apertures", (pass) => bodies.encodeApertures(pass));
    const tiledP2G = this.tiledP2G;
    seq.section("p2g", (pass) => (tiledP2G ? tiledP2G.encode(pass, this.numParticles) : pc.runLinear(pass, K.p2g, this.numParticles, WG)));
    if (nb) seq.section("nb deposit", (pass) => nb.encodeDeposit(pass));
    if (K.advectAir) {
      const advectAir = K.advectAir;
      seq.section("advect air", (pass) => pc.runLinear(pass, advectAir, faces, WG));
    }
    seq.section("normalize", (pass) => pc.runLinear(pass, K.normalize, faces, WG));
    if (this.surfaceTension > 0 && this.tensionEnabled) {
      // Before classify, which builds the pressure right-hand side from these velocities.
      seq.section("surface tension", (pass) => {
        for (const kernel of K.tension) pc.runLinear(pass, kernel, cells, WG);
        pc.runLinear(pass, K.tensionApply, faces, WG);
      });
    }
    const uf = this.uf;
    if (uf) {
      seq.section("two fluids", (pass) => {
        pc.run(pass, uf.kernels.resetSpray, 1);
        pc.runLinear(pass, uf.kernels.cellFraction, cells, WG);
        for (const kernel of uf.kernels.airBand) pc.runLinear(pass, kernel, cells, WG);
        pc.runLinear(pass, uf.kernels.dispersed, this.numParticles, WG);
        pc.runLinear(pass, uf.kernels.closure, cells, WG);
        pc.runLinear(pass, uf.kernels.faceSolve, faces, WG);
      });
    }
    if (region) {
      seq.section("region", (pass) => region.encode(pass));
    }
    // Two-phase: every open face already has a velocity (air or liquid), nothing to extrapolate.
    if (!this.shaderConfig.twoPhase) seq.section("extrapolate (pre-force)", extrapolate("old"));
    seq.section("classify", (pass) => {
      pc.runLinear(pass, K.classify, cells, WG);
      if (this.settings.densityCorrection > 0) {
        pc.runLinear(pass, K.volumeCorrection, cells, WG);
        if (K.airShift) pc.runLinear(pass, K.airShift, cells, WG);
      }
    });
    if (options.stopBeforePressure) {
      // Leaves the pressure problem (beta, cell types, rhs, warm start) exactly as the solve
      // would see it, for capturePressureProblem. The simulation state is left mid-step.
      seq.end();
      return;
    }
    this.pressure.maxIterations = this.settings.adaptivePressure ? this.pressureBudget : this.settings.pressureIterations;
    seq.section("pressure solve", (pass) => this.pressure.encode(pass));
    if (bodies) seq.section("body forces", (pass) => bodies.encodeForces(pass));
    seq.section("project", (pass) => pc.runLinear(pass, K.project, faces, WG));
    if (!this.shaderConfig.twoPhase) seq.section("extrapolate (projected)", extrapolate("new"));
    if (nb) nb.encodeBand(encoder, seq);
    // The particle tiles P2G built still hold: nothing has moved a particle since (narrow
    // band: the particles reseeded since get their own G2P).
    const tiledG2P = this.tiledG2P;
    seq.section("g2p + advect", (pass) => {
      if (tiledG2P) this.particleTiles!.dispatchTiles(pass, tiledG2P);
      else pc.runLinear(pass, K.g2pAdvect, this.numParticles, WG);
      nb?.encodeReseededG2P(pass);
    });
    const whitewater = this.whitewaterActive ? this.whitewater : null;
    if (whitewater) seq.section("white water", (pass) => whitewater.encode(pass));
    seq.section("max speed", (pass) => this.maxSpeedReduction.encode(pass));
    seq.end();
    profiler?.resolve(encoder);

    this.lastDt = dt;
    this.simTime += dt;
    this.stepCount++;
  }

  /**
   * The pressure solve this state would run next -- right-hand side, coefficients, cell
   * types and warm start -- as plain arrays, for solving and timing it on its own
   * (webgpu-compute-kit's PoissonBenchCase). Runs the first half of a step, so restore a
   * snapshot afterwards to continue.
   */
  async capturePressureProblem(dt: number): Promise<{ beta: Float32Array; flags: Uint32Array; rhs: Float32Array; x0: Float32Array }> {
    this.step(dt, undefined, "sections", { stopBeforePressure: true });
    const g = this.grid;
    const [beta, rhs, x0] = await readBuffers(this.device, [
      { buffer: this.faceBeta, byteLength: g.numFaces * 4 },
      { buffer: this.rhs, byteLength: g.numCells * 4 },
      { buffer: this.pressureField, byteLength: g.numCells * 4 },
    ]);
    const [flags] = await readBuffers(this.device, [{ buffer: this.cellType, byteLength: g.numCells * 4 }], "u32");
    return { beta: beta!, flags: flags as Uint32Array, rhs: rhs!, x0: x0! };
  }

  /** Every GPU buffer that carries state from one step to the next (plus scratch that is
   * rewritten each step -- copying it too keeps the list obviously complete). */
  private stateBuffers(): GPUBuffer[] {
    return [
      this.positions,
      this.velocities,
      this.accum,
      this.gridVel,
      this.facePhi,
      this.faceBeta,
      this.valid,
      this.cellType,
      this.rhs,
      this.pressureField,
      this.scalars,
      ...(this.airVel ? [this.airVel] : []),
      ...(this.particlePhi ? [this.particlePhi] : []),
      ...(this.liquidSpray ? [this.liquidSpray.list, this.liquidSpray.draw] : []),
      ...(this.nb ? this.nb.stateBuffers : []),
      ...(this.whitewater ? this.whitewater.stateBuffers : []),
    ];
  }

  /** Whether the tank roams the sea (scene.sea.roam): shiftWindow moves it. */
  get roams(): boolean {
    return this.windowShift !== null;
  }

  /** Moves a roaming tank sx cells along +x and sz along +z across the sea (roam.ts), between
   * steps. Its water stays where it is in the world -- in the tank's coordinates it moves the
   * other way, as does anything the caller keeps in them (the camera). A shift as wide as the
   * tank or wider jumps it: all of it comes in, its water the sea's there plus what the old
   * water stood off the swell (relocate.ts hides the tank while that settles). */
  shiftWindow(sx: number, sz: number): void {
    if (!this.windowShift) throw new Error(`${this.scene.name} does not roam`);
    sx = Math.trunc(sx);
    sz = Math.trunc(sz);
    if (sx === 0 && sz === 0) return;
    this.seaOrigin = [this.seaOrigin[0] + sx * this.grid.dx, this.seaOrigin[1] + sz * this.grid.dx];
    this.bodies?.shift(sx * this.grid.dx, sz * this.grid.dx);
    const encoder = this.device.createCommandEncoder({ label: "window shift" });
    this.windowShift.encode(encoder, sx, sz);
    // The particles it added, counted in (params and dispatch sizes) for the renderer: until the
    // next step, it drew none past the old count.
    this.nb!.encodeRecount(encoder);
    this.device.queue.submit([encoder.finish()]);
  }

  /** Copies the whole simulation state (GPU and CPU side) so it can be restored later --
   * benchmarks time the same step from the same state again and again. */
  snapshot(): SolverSnapshot {
    const encoder = this.device.createCommandEncoder();
    const buffers = this.stateBuffers().map((b) => {
      const copy = createStorageBuffer(this.device, b.size, 0, `${b.label} snapshot`);
      encoder.copyBufferToBuffer(b, 0, copy, 0, b.size);
      return copy;
    });
    this.device.queue.submit([encoder.finish()]);
    const { simTime, stepCount, lastDt, maxSpeed, numParticles, pressureBudget } = this;
    return { buffers, simTime, stepCount, lastDt, maxSpeed, numParticles, pressureBudget, gravity: [...this.gravity] as [number, number, number], seaOrigin: [...this.seaOrigin] as [number, number] };
  }

  restore(snap: SolverSnapshot): void {
    const encoder = this.device.createCommandEncoder();
    this.stateBuffers().forEach((b, i) => encoder.copyBufferToBuffer(snap.buffers[i]!, 0, b, 0, b.size));
    this.device.queue.submit([encoder.finish()]);
    this.simTime = snap.simTime;
    this.stepCount = snap.stepCount;
    this.lastDt = snap.lastDt;
    this.maxSpeed = this.pacingSpeed = snap.maxSpeed;
    this.pacingSpeedAt = snap.simTime;
    this.numParticles = snap.numParticles;
    this.pressureBudget = snap.pressureBudget;
    this.gravity = [...snap.gravity];
    this.seaOrigin = [...snap.seaOrigin];
  }

  /** The whole simulation state read back to the CPU: snapshot's buffers and CPU fields, the white water's
   * switch and the bodies' state (BodyCoupling.saveState) with them. A film's --save-state writes it to disk
   * at the end of a run and --resume-state carries the run on from it (in a solver built for the same scene
   * at the same resolution: loadState checks the buffers' sizes). */
  async saveState(): Promise<SavedSolverState> {
    const bufs = this.stateBuffers();
    const encoder = this.device.createCommandEncoder({ label: "save state" });
    const staging = bufs.map((b) => {
      const st = this.device.createBuffer({ size: b.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, label: `${b.label} save` });
      encoder.copyBufferToBuffer(b, 0, st, 0, b.size);
      return st;
    });
    this.device.queue.submit([encoder.finish()]);
    const buffers: Uint8Array[] = [];
    // (mapped one at a time: a film-scale state is several GB)
    for (const st of staging) {
      await st.mapAsync(GPUMapMode.READ);
      buffers.push(new Uint8Array(st.getMappedRange().slice(0)));
      st.unmap();
      st.destroy();
    }
    const { simTime, stepCount, lastDt, maxSpeed, numParticles, pressureBudget, whitewaterActive } = this;
    return {
      version: 1,
      scene: this.scene.name,
      dims: [this.grid.nx, this.grid.ny, this.grid.nz],
      cpu: { simTime, stepCount, lastDt, maxSpeed, numParticles, pressureBudget, whitewaterActive, gravity: [...this.gravity] as [number, number, number], seaOrigin: [...this.seaOrigin] as [number, number] },
      bodies: this.bodies?.saveState() ?? null,
      buffers,
    };
  }

  /** Puts back what saveState took (see there). */
  loadState(s: SavedSolverState): void {
    if (s.version !== 1) throw new Error(`saved state version ${s.version}, this solver loads 1`);
    const dims = [this.grid.nx, this.grid.ny, this.grid.nz];
    if (s.scene !== this.scene.name || s.dims.join() !== dims.join()) throw new Error(`saved state is ${s.scene} at ${s.dims.join("x")}, this solver ${this.scene.name} at ${dims.join("x")}`);
    const bufs = this.stateBuffers();
    if (s.buffers.length !== bufs.length) throw new Error(`saved state has ${s.buffers.length} buffers, this solver ${bufs.length}`);
    bufs.forEach((b, i) => {
      const d = s.buffers[i]!;
      if (d.byteLength !== b.size) throw new Error(`saved state buffer ${i} (${b.label}) is ${d.byteLength} bytes, this solver's ${b.size}`);
      this.device.queue.writeBuffer(b, 0, d.buffer as ArrayBuffer, d.byteOffset, d.byteLength);
    });
    const c = s.cpu;
    this.simTime = c.simTime;
    this.stepCount = c.stepCount;
    this.lastDt = c.lastDt;
    this.maxSpeed = this.pacingSpeed = c.maxSpeed;
    this.pacingSpeedAt = c.simTime;
    this.numParticles = c.numParticles;
    this.pressureBudget = c.pressureBudget;
    this.whitewaterActive = c.whitewaterActive;
    this.gravity = [...c.gravity];
    this.seaOrigin = [...c.seaOrigin];
    if (this.bodies && s.bodies) this.bodies.loadState(s.bodies);
    else if (this.bodies || s.bodies) throw new Error("saved state and solver disagree on bodies");
  }

  /** Sizes the next solves from how many iterations the last one needed. A solve that ran out
   * of budget before converging grows it by half (and the margin) rather than jumping to the
   * cap: it was one or two iterations short, typically -- glugging's 6-iteration solves ran
   * out of their 9 every few frames, and each time the next solve paid for all 30. A hard
   * moment (a splash) still reaches the cap within a few frames: 9 -> 17 -> 29 -> 30. It
   * comes back down one iteration per read: every encoded iteration is dispatched (converged
   * or not), so a budget dropping straight back would swing the step's GPU time frame to frame. */
  private updatePressureBudget(scalars: Float32Array): void {
    const cap = this.settings.pressureIterations;
    const used = scalars[POISSON_SCALAR.ITERATIONS]!;
    if (!Number.isFinite(used)) return;
    this.pressureIterationsUsed = used;
    // The solve freezes once r.z <= tolerance * r.z(initial) (see the kit's updateXRSource).
    const rz = Math.min(scalars[POISSON_SCALAR.RZ0]!, scalars[POISSON_SCALAR.RZ1]!);
    const converged = rz <= this.settings.pressureTolerance * scalars[POISSON_SCALAR.RZ_INIT]!;
    const next = used >= this.pressure.maxIterations && !converged ? Math.ceil(1.5 * used) + PRESSURE_MARGIN : Math.ceil(used) + PRESSURE_MARGIN;
    this.pressureBudget = Math.min(cap, Math.max(PRESSURE_MIN_ITERATIONS, next, this.pressureBudget - 1));
  }

  /** Non-blocking: starts a read of the max-speed scalar unless one is already in flight,
   * and updates `maxSpeed` whenever it lands. Never awaited on the live frame path (only by
   * advanceFrameExact). */
  private refreshMaxSpeed(): Promise<void> {
    if (this.pendingRead) return this.pendingRead;
    const nb = this.nb;
    return (this.pendingRead = this.readback
      .read([
        { buffer: this.scalars, byteLength: SCALAR.COUNT * 4 },
        { buffer: this.pressure.scalars, byteLength: POISSON_SCALAR.COUNT * 4 },
        ...(nb ? [nb.countRead] : []),
        ...(this.bodies ? [this.bodies.forceRead] : []),
      ])
      .then(([values, pressure, ...rest]) => {
        const counts = nb ? rest.shift() : undefined;
        const forces = this.bodies ? rest.shift() : undefined;
        if (nb && counts) this.numParticles = new Uint32Array(counts.buffer)[NB_COUNT.LIVE]!;
        if (this.bodies && forces) this.bodies.takeForces(forces);
        const speed = values![SCALAR.MAX_SPEED]!;
        if (Number.isFinite(speed)) this.setMaxSpeed(speed);
        this.updatePressureBudget(pressure!);
      })
      .catch(() => {})
      .finally(() => {
        this.pendingRead = null;
      }));
  }

  /** Narrow band: the CPU's particle count, from the GPU's (it is otherwise refreshed with
   * the max speed, a frame or two late). */
  async syncParticleCount(): Promise<void> {
    if (this.nb) this.numParticles = await this.nb.readCount();
  }

  /** Frees the solver's GPU memory (benchmarks build many sizes in one process). */
  /** A range of the transient particle buffer: `slot` = [bytes per particle before it, bytes
   * per particle in it] (see TRANSIENT). */
  transientRange([before, bytes]: readonly [number, number]): GPUBufferBinding {
    return { buffer: this.transient, offset: this.capacity * before, size: this.capacity * bytes };
  }

  destroy(): void {
    this.seaDeparture?.destroy();
    for (const b of this.stateBuffers()) b.destroy();
    this.transient.destroy();
    this.paramsBuffer.destroy();
    this.tensionField.destroy();
    this.tensionNormals.destroy();
    this.correctionShift.destroy();
    this.pressure.destroy();
    this.maxSpeedReduction.destroy();
    this.apertures.destroy();
    this.bodies?.destroy();
    this.region?.destroy();
    this.staged.destroy();
    this.readback.destroy();
    this.particleTiles?.destroy();
    this.nb?.destroy();
    this.whitewater?.destroy();
    if (this.uf) for (const b of [this.uf.airAdv, this.uf.faceFrac, this.uf.coef, this.uf.cellFrac, this.uf.dispersedCells, this.uf.closure, this.uf.slip, ...(this.uf.airBand ?? [])]) b.destroy();
  }

  /** Full diagnostic readback (tests / verification only -- this one is awaited). */
  async readDiagnostics(): Promise<{ scalars: Float32Array; positions: Float32Array; velocities: Float32Array; cellType: Uint32Array }> {
    if (this.nb) this.numParticles = await this.nb.readCount();
    const [scalars, positions, velocities] = await readBuffers(this.device, [
      { buffer: this.scalars, byteLength: SCALAR.COUNT * 4 },
      { buffer: this.positions, byteLength: this.numParticles * 16 },
      { buffer: this.velocities, byteLength: this.numParticles * 16 },
    ]);
    const [cellType] = await readBuffers(this.device, [{ buffer: this.cellType, byteLength: this.grid.numCells * 4 }], "u32");
    return { scalars: scalars!, positions: positions!, velocities: velocities!, cellType: cellType! };
  }
}
