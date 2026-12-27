import { OrbitCamera, type Vec3 } from "webgpu-compute-kit";
import { gridLayout, SCENES, type Scene, type SceneKey } from "./scene.js";
import { seedingPhases, type Seeding } from "./seeding.js";
import { DEFAULT_SETTINGS, FlipSolver, narrowBandWidth, type SolverSettings } from "./solver.js";

/** What the app's URL parameters (and the benchmark) can change about a simulation. */
export interface SimulationOptions {
  /** Cells per meter; default: the scene's own. */
  res?: number;
  cfl?: number;
  /** Pressure iterations; default: the scene's own, else the solver default. */
  iterations?: number;
  /** Multiplier of the default volume-drift correction; default: the scene's own setting. */
  volumeCorrection?: number;
  airDensity?: number;
  preconditioner?: SolverSettings["preconditioner"];
  /** Size each pressure solve from the last one (default true; see SolverSettings). */
  adaptivePressure?: boolean;
  /** See SolverSettings.pressureTolerance. */
  pressureTolerance?: number;
  /** See SolverSettings.sparseGrid (default true). */
  sparseGrid?: boolean;
  /** See SolverSettings.pressureSmoother. */
  pressureSmoother?: SolverSettings["pressureSmoother"];
  /** See SolverSettings.pressureFusion. */
  pressureFusion?: string;
  /** See SolverSettings.pressureOmega. */
  pressureOmega?: number;
  /** See SolverSettings.pressureTail. */
  pressureTail?: number;
  /** See SolverSettings.pressureTailWorkgroup. */
  pressureTailWorkgroup?: number;
  /** See SolverSettings.p2g. */
  p2g?: SolverSettings["p2g"];
  /** See SolverSettings.g2p. */
  g2p?: SolverSettings["g2p"];
  /** See SolverSettings.narrowBand. */
  narrowBand?: number;
  /** Surface tension sigma / rho_liquid (m^3/s^2); default: the scene's own. */
  surfaceTension?: number;
  seed?: number;
  /** See SolverSettings.jitter. */
  jitter?: number;
  /** See SolverSettings.offline. */
  offline?: boolean;
  /** See SolverSettings.whitewater. */
  whitewater?: boolean;
  /** See SolverSettings.twoPhaseModel. */
  twoPhaseModel?: SolverSettings["twoPhaseModel"];
  /** See SolverSettings.uniFluids. */
  uniFluids?: SolverSettings["uniFluids"];
  /** The scene builder's own options (a variant of the scene: TsunamiOptions, ...). */
  sceneOptions?: object;
}

/** Builds a scene and its solver exactly as the app does. */
/** `seeding`: the starting particles, if already known (FlipSolver's; full FLIP only). A cache
 * replay passes blank ones of the cached count, so it skips the CPU seeding it would overwrite. */
export function createSimulation(device: GPUDevice, sceneKey: SceneKey, options: SimulationOptions = {}, seeding?: Seeding): { scene: Scene; solver: FlipSolver } {
  const scene = buildScene(sceneKey, options);
  return { scene, solver: new FlipSolver(device, scene, solverSettings(scene, options), seeding) };
}

/** createSimulation for big grids, in phases: before each, `onPhase` gets a description and
 * the page gets a moment to repaint (each phase still blocks while it runs, at most a few
 * seconds at 60M cells). Resolves once the GPU has the starting state. */
export async function buildSimulation(
  device: GPUDevice,
  sceneKey: SceneKey,
  options: SimulationOptions,
  onPhase: (description: string) => void,
): Promise<{ scene: Scene; solver: FlipSolver }> {
  const repaint = () => new Promise((r) => setTimeout(r, 20));
  const scene = buildScene(sceneKey, options);
  const settings = solverSettings(scene, options);
  const grid = gridLayout(scene);
  // Full FLIP seeds on the CPU, in phases; the narrow band on the GPU, inside the constructor.
  let seeding: Seeding | undefined;
  if (narrowBandWidth(scene, grid, settings) === 0) {
    const phases = seedingPhases(scene, grid);
    let next = phases.next();
    while (!next.done) {
      onPhase(next.value);
      await repaint();
      next = phases.next();
    }
    seeding = next.value;
  }
  onPhase("Allocating GPU memory and compiling shaders");
  await repaint();
  const solver = new FlipSolver(device, scene, settings, seeding);
  onPhase("Seeding on the GPU");
  await device.queue.onSubmittedWorkDone();
  await solver.syncParticleCount();
  return { scene, solver };
}

// Each scene has its own default resolution (a narrow pipe needs finer cells than a tank).
function buildScene(sceneKey: SceneKey, options: SimulationOptions): Scene {
  const build = SCENES[sceneKey].build as (cellsPerMeter?: number, targetCfl?: number, sceneOptions?: object) => Scene;
  const scene: Scene = build(options.res, options.cfl ?? 4, options.sceneOptions);
  scene.baseCellsPerMeter = SCENES[sceneKey].build().cellsPerMeter;
  if (options.airDensity !== undefined) {
    if (scene.airDensity !== undefined) scene.airDensity = options.airDensity;
    else if (options.airDensity > 0) {
      // A free-surface scene given an air density gets its air simulated (two fluids), the
      // lid opened: its air was the outside air, at ambient pressure. (Sealed, a draining
      // tank must take its air back up the drain: the whirlpool slowed 6-fold, glugging.)
      scene.airDensity = options.airDensity;
      scene.open = { ...scene.open, y1: true };
    }
  }
  return scene;
}

export function solverSettings(scene: Scene, options: SimulationOptions): SolverSettings {
  return {
    ...DEFAULT_SETTINGS,
    pressureIterations: Math.round(options.iterations ?? scene.pressureIterations ?? DEFAULT_SETTINGS.pressureIterations),
    densityCorrection:
      options.volumeCorrection !== undefined
        ? options.volumeCorrection * DEFAULT_SETTINGS.densityCorrection
        : (scene.densityCorrection ?? DEFAULT_SETTINGS.densityCorrection),
    preconditioner: options.preconditioner ?? DEFAULT_SETTINGS.preconditioner,
    adaptivePressure: options.adaptivePressure ?? DEFAULT_SETTINGS.adaptivePressure,
    pressureTolerance: options.pressureTolerance ?? DEFAULT_SETTINGS.pressureTolerance,
    sparseGrid: options.sparseGrid ?? DEFAULT_SETTINGS.sparseGrid,
    pressureSmoother: options.pressureSmoother,
    pressureFusion: options.pressureFusion,
    pressureOmega: options.pressureOmega,
    pressureTail: options.pressureTail,
    pressureTailWorkgroup: options.pressureTailWorkgroup,
    p2g: options.p2g ?? DEFAULT_SETTINGS.p2g,
    g2p: options.g2p ?? DEFAULT_SETTINGS.g2p,
    narrowBand: options.narrowBand ?? DEFAULT_SETTINGS.narrowBand,
    seed: options.seed,
    jitter: options.jitter ?? DEFAULT_SETTINGS.jitter,
    surfaceTension: options.surfaceTension,
    offline: options.offline,
    whitewater: options.whitewater,
    twoPhaseModel: options.twoPhaseModel,
    uniFluids: options.uniFluids,
  };
}

export function domainOf(solver: FlipSolver): Vec3 {
  const g = solver.grid;
  return [g.nx * g.dx, g.ny * g.dx, g.nz * g.dx];
}

/** The starting view: wide tanks are seen from a bit above the low water; tall
 * containers are framed whole. `open`: a tank roaming the open sea (scene.sea.roam), whose
 * wakes reach kilometres out -- the camera can pull back to see them. */
export function defaultCamera(domain: Vec3, view?: Scene["view"], open = false): OrbitCamera {
  const tall = domain[1] > Math.max(domain[0], domain[2]);
  return new OrbitCamera({
    target: view?.target ?? [domain[0] / 2, domain[1] * (tall ? 0.5 : 0.25), domain[2] / 2],
    yaw: view?.yaw ?? 0.55,
    pitch: view?.pitch ?? (tall ? 0.22 : 0.42),
    distance: view?.distance ?? (tall ? domain[1] * 2.1 : Math.max(domain[0], domain[2]) * 1.45),
    near: 0.05,
    far: open ? 20000 : 100,
    minDistance: 0.4,
    maxDistance: open ? 3000 : 20,
    // Stay above the ground plane, and short of looking straight down (where yaw degenerates).
    minPitch: 0.03,
    maxPitch: 1.45,
  });
}

/** The seed the benchmarks and A/B scripts share, so their runs start from the same particles. */
export const BENCH_SEED = 20260929;

/** Runs app-sized frames until simulated time reaches `seconds`; returns the steps taken.
 * Paces on the GPU (not rAF, which a background window never fires), which also lets the
 * max-speed readback land, so the adaptive dt schedule matches the live app's. */
export async function advanceTo(device: GPUDevice, solver: FlipSolver, seconds: number): Promise<number> {
  let steps = 0;
  while (solver.simTime < seconds - 1e-6) {
    steps += solver.advanceFrame(1 / 60);
    await device.queue.onSubmittedWorkDone();
  }
  return steps;
}
