import type { Sea } from "./sea.js";
import { solidField, type MaterialKey, type SolidField, type SolidShape, type SolidSpec, type Terrain } from "./solids.js";
/** Scene description and grid layout. A scene is a box-shaped tank (solid walls on all six
 * sides, open air above the liquid) plus one or more axis-aligned blocks of liquid at rest.
 * y is up; gravity is -y. */

export interface Box {
  min: [number, number, number];
  max: [number, number, number];
}

export interface Scene {
  name: string;
  /** Tank interior size in meters. */
  domain: [number, number, number];
  /** Grid cells per meter. */
  cellsPerMeter: number;
  /** The scene's own (default) cells per meter, when built at another resolution (setup.ts):
   * resolution-dependent calibration (the white water's emission, whitewater.ts) scales from
   * it. Unset: the scene is at its own resolution. */
  baseCellsPerMeter?: number;
  liquid: Box[];
  gravity: number;
  /** Target CFL number for the global adaptive step (Algorithm 1, line 6). */
  targetCfl: number;
  /** Interior solid geometry beyond the tank walls (solids.ts; solidOf gives its field). */
  solid?: SolidSpec;
  /** A drain, likewise twice (WGSL: `fn sceneSink(p: vec3f) -> bool`): liquid that reaches
   * it leaves the tank (see ShaderConfig.sinkWgsl). Free surface or two fluids. */
  sink?: { test: (p: readonly [number, number, number]) => boolean; wgsl: string };
  /** The liquid's starting velocity (default: at rest), twice like the solids: in TS (`at`,
   * for seeded particles) and in WGSL (`fn sceneInitialVelocity(p: vec3f) -> vec3f`, for the
   * narrow band's grid-carried liquid). */
  initialVelocity?: { at: (p: readonly [number, number, number]) => [number, number, number]; wgsl: string };
  /** Air density relative to the liquid. Set: air is simulated (two-phase) and the domain is
   * sealed. Unset: free surface, air is empty space at p = 0. */
  airDensity?: number;
  /** Pressure-solve iterations, if this scene needs more than the default. */
  pressureIterations?: number;
  /** Volume-drift correction gain, if not the default. */
  densityCorrection?: number;
  /** Surface tension sigma / rho_liquid in m^3/s^2, if not the default (see
   * SolverSettings.surfaceTension). */
  surfaceTension?: number;
  /** Sides of the tank left open: liquid flows out through them and is gone. The floor stays
   * closed; the lid (y1) is only for two-phase scenes with the two-fluid model, where air
   * flows through open sides too, at its hydrostatic pressure. */
  open?: Partial<Record<"x0" | "x1" | "y1" | "z0" | "z1", boolean>>;
  /** Open sea beyond the tank (sea.ts): its level, and swells generated along +x. */
  sea?: Sea;
  /** The camera's home view (default: the whole tank from the front and above). */
  view?: { target: [number, number, number]; yaw: number; pitch: number; distance: number };
  /** The look it opens in (looks.ts) unless one is asked for. Default: studio. */
  look?: string;
  /** Glass outlines to draw (defaults to the tank). */
  glass?: GlassShape[];
}

export type GlassShape =
  | { kind: "box"; min: [number, number, number]; max: [number, number, number] }
  | { kind: "cylinder"; center: [number, number]; radius: number; y0: number; y1: number };

/** A dam break in a tank shaped like the Kleefsman et al. (2005) / Marrone et al. benchmark
 * the paper validates against (3.22 x 1 x 1 m, a 1.228 m column 0.55 m deep at one end),
 * without the obstacle box. */
export function damBreak(cellsPerMeter: number = 32, targetCfl: number = 4): Scene {
  return {
    name: "dam break",
    domain: [3.22, 1.0, 1.0],
    cellsPerMeter,
    liquid: [{ min: [0, 0, 0], max: [1.228, 0.55, 1.0] }],
    gravity: 9.81,
    targetCfl,
  };
}

/** The dam break with the air simulated (two fluids, unifluids.ts) and the lid open: the
 * collapsing column pushes the air ahead of it, and the run-up at the far wall throws spray
 * that the air slows and the renderer draws as droplets. */
export function damBreakAir(cellsPerMeter: number = 40, targetCfl: number = 4): Scene {
  return { ...damBreak(cellsPerMeter, targetCfl), name: "dam break in air", airDensity: 0.0012, open: { y1: true } };
}

/** A block of water thrown down into a pool, the air simulated (two fluids, unifluids.ts) and
 * the lid open: a crown and a rebound jet, and their spray. */
export function splash(cellsPerMeter: number = 64, targetCfl: number = 4): Scene {
  const [L, H, W] = [1.0, 1.0, 1.0];
  const block = { min: [0.4, 0.42, 0.4] as [number, number, number], max: [0.6, 0.62, 0.6] as [number, number, number] };
  const speed = 3;
  return {
    name: "splash",
    domain: [L, H, W],
    cellsPerMeter,
    liquid: [{ min: [0, 0, 0], max: [L, 0.25, W] }, block],
    gravity: 9.81,
    targetCfl,
    airDensity: 0.0012,
    open: { y1: true },
    initialVelocity: {
      at: ([, y]) => [0, y > 0.3 ? -speed : 0, 0],
      wgsl: `fn sceneInitialVelocity(p: vec3f) -> vec3f { return vec3f(0.0, select(0.0, -${speed}.0, p.y > 0.3), 0.0); }`,
    },
  };
}

/** A flood down a city street (Tide's own scene, not from the paper): a reservoir at one end
 * of a street of brick and plaster buildings collapses and surges down it -- over the kerbs,
 * round the corner of a side alley, into a small plaza with a column -- and away out of the
 * far end, which is open (the street and its buildings go on past the simulated block). No
 * glass: the reservoir is held by concrete walls. 1:20 scale-ish: the street is 0.7 m across. */
export function flood(cellsPerMeter: number = 40, targetCfl: number = 4): Scene {
  const [L, H, W] = [4.4, 1.2, 2.4];
  const street: [number, number] = [0.85, 1.55];
  const city = 1.25;
  const kerb = 0.035;
  // How far the street carries on, unsimulated, past the open end.
  const beyond = L + 4;
  const shapes: SolidShape[] = [
    // The reservoir's floor and walls (outside the tank: they stand where its walls are).
    { kind: "box", min: [-0.6, -0.2, -0.6], max: [city, 0.0, W + 0.6], material: "concrete" },
    { kind: "box", min: [-0.15, -0.2, -0.15], max: [0.0, 0.8, W + 0.15], material: "concrete" },
    { kind: "box", min: [-0.15, -0.2, -0.15], max: [city + 0.1, 0.8, 0.0], material: "concrete" },
    { kind: "box", min: [-0.15, -0.2, W], max: [city + 0.1, 0.8, W + 0.15], material: "concrete" },
    // The road and its pavements, raised kerb-high either side of the street.
    { kind: "box", min: [city, -0.2, -0.2], max: [beyond, 0.0, W + 0.2], material: "asphalt" },
    { kind: "box", min: [city, -0.2, -0.2], max: [beyond, kerb, street[0]], material: "concrete" },
    { kind: "box", min: [city, -0.2, street[1]], max: [beyond, kerb, W + 0.2], material: "concrete" },
  ];
  // Buildings: [x0, x1, height, material] along each side, set back from the kerb.
  const north: [number, number, number, MaterialKey][] = [
    [1.35, 2.05, 0.95, "brick"],
    [2.05, 2.55, 0.7, "plaster"],
    // (A side alley from 2.55 to 2.85.)
    [2.85, 3.45, 1.0, "brick"],
    [3.45, 4.4, 0.8, "plaster"],
    [4.6, 5.5, 1.1, "brick"],
    [5.5, 6.6, 0.75, "plaster"],
    [6.8, beyond, 0.95, "brick"],
  ];
  const south: [number, number, number, MaterialKey][] = [
    [1.35, 1.95, 0.75, "plaster"],
    [1.95, 2.75, 1.05, "brick"],
    // (The plaza from 2.75 to 3.6.)
    [3.6, 4.4, 0.9, "brick"],
    [4.6, 5.8, 0.8, "plaster"],
    [5.8, beyond, 1.0, "brick"],
  ];
  for (const [x0, x1, h, material] of north) shapes.push({ kind: "box", min: [x0, 0, -0.2], max: [x1, h, street[0] - 0.1], round: 0.01, material });
  for (const [x0, x1, h, material] of south) shapes.push({ kind: "box", min: [x0, 0, street[1] + 0.1], max: [x1, h, W + 0.2], round: 0.01, material });
  // The plaza's column and a low planter wall across the back of it.
  shapes.push({ kind: "cylinder", center: [3.17, 2.0], radius: 0.07, y0: 0, y1: 0.6, material: "plaster" });
  shapes.push({ kind: "box", min: [2.85, 0, 2.15], max: [3.5, 0.12, 2.3], round: 0.01, material: "concrete" });
  return {
    name: "flood",
    domain: [L, H, W],
    cellsPerMeter,
    liquid: [{ min: [0, 0, 0], max: [1.0, 0.65, W] }],
    gravity: 9.81,
    targetCfl,
    solid: { shapes },
    open: { x1: true },
    glass: [],
    // Down the street from above the reservoir.
    view: { target: [2.6, 0.15, 1.2], yaw: -1.57, pitch: 0.45, distance: 2.6 },
  };
}

/** A lagoon (Tide's own scene): swells roll in from the open sea, break over a reef lip
 * that lies just under the surface -- through a channel cut in it they run on unbroken --
 * cross a shallow lagoon and wash up a sand beach. Hills close the cove on both sides, so
 * the tank's side walls sit inside land; the open sea beyond its seaward side is drawn by
 * the renderer as the same waves (sea.ts). No glass. */
export function lagoon(cellsPerMeter: number = 32, targetCfl: number = 4): Scene {
  const [L, H, W] = [4.5, 0.9, 3.0];
  const level = 0.35;
  const terrain: Terrain = {
    // Out at sea, deep; the reef lip a few centimetres under the surface; the lagoon; the beach.
    alongX: [
      [-6, -0.8],
      [0, 0.0],
      [1.2, 0.06],
      [1.45, 0.28],
      [1.65, 0.12],
      [3.1, 0.15],
      [4.1, 0.42],
      [L + 2, 0.7],
    ],
    // Hills down both sides of the cove: above the water all along the tank's side walls,
    // so the only water at the tank's edge is at sea, where the waves come in. Out to sea,
    // as the sea bed drops away, they sink into headlands under the water.
    alongZ: [
      [-1.6, 0.8],
      [0.05, 0.44],
      [0.6, 0.0],
      [W - 0.6, 0.0],
      [W - 0.05, 0.46],
      [W + 1.6, 0.85],
    ],
    mounds: [
      // The channel through the reef.
      { x: 1.45, z: 1.75, radius: 0.28, height: -0.16 },
      // Coral heads in the lagoon.
      { x: 2.3, z: 0.9, radius: 0.18, height: 0.12 },
      { x: 2.6, z: 2.2, radius: 0.15, height: 0.1 },
      // A shoreline that is not ruler-straight: bays and spits along both sides, and a
      // point running out into the lagoon.
      { x: 2.0, z: 0.35, radius: 0.35, height: -0.18 },
      { x: 3.3, z: 0.45, radius: 0.4, height: 0.16 },
      { x: 2.8, z: W - 0.4, radius: 0.35, height: -0.16 },
      { x: 1.0, z: W - 0.35, radius: 0.3, height: 0.12 },
      { x: 3.7, z: 1.6, radius: 0.45, height: -0.08 },
    ],
    ripple: { amplitude: 0.015, wavelength: 0.45 },
    extent: { min: [-12, -30], max: [L + 40, W + 30] },
    // Not below the tank's floor anywhere in it (the sea bed at its seaward side is at the
    // floor, and the ripple and the reef channel would dip through it); out to sea it falls.
    minimum: { height: 0.01, x: -0.5 },
  };
  const rocks: SolidShape[] = [
    { kind: "sphere", center: [1.35, 0.25, 0.7], radius: 0.13, material: "rock" },
    { kind: "sphere", center: [1.5, 0.27, 2.45], radius: 0.11, material: "rock" },
    { kind: "sphere", center: [3.9, 0.4, 0.55], radius: 0.16, material: "rock" },
    { kind: "sphere", center: [4.1, 0.46, 2.4], radius: 0.12, material: "rock" },
  ];
  return {
    name: "lagoon",
    domain: [L, H, W],
    cellsPerMeter,
    liquid: [{ min: [0, 0, 0], max: [L, level, W] }],
    gravity: 9.81,
    targetCfl,
    solid: { shapes: [{ kind: "terrain", terrain, material: "sand" }, ...rocks] },
    sea: { level, floor: 0.0, waves: { height: 0.09, period: 1.15, zone: 0.8 } },
    glass: [],
    // From the beach, out over the lagoon and the reef to the open sea.
    view: { target: [1.9, 0.3, 1.5], yaw: 1.57, pitch: 0.3, distance: 3.6 },
    look: "lagoon",
  };
}

/** Open ocean (Tide's own scene): a patch of the sea, simulated, with the open sea beyond all
 * four of its sides -- the swell comes in through whichever sides it meets first and goes out
 * through the others, through relaxation zones all round (sea.ts), and the renderer draws the
 * same waves on out to the horizon. No glass, no ground in sight but the sea bed. */
export function openOcean(cellsPerMeter: number = 32, targetCfl: number = 4): Scene {
  const [L, H, W] = [4.0, 0.8, 4.0];
  const level = 0.45;
  return {
    name: "ocean",
    domain: [L, H, W],
    cellsPerMeter,
    liquid: [{ min: [0, 0, 0], max: [L, level, W] }],
    gravity: 9.81,
    targetCfl,
    sea: {
      level,
      floor: 0.0,
      sides: { x0: true, x1: true, z0: true, z1: true },
      bed: false,
      roam: true,
      waves: { height: 0.1, period: 1.2, zone: 0.7, direction: 0.35 },
    },
    glass: [],
    view: { target: [L / 2, level, W / 2], yaw: 2.2, pitch: 0.32, distance: 3.2 },
    look: "ocean",
  };
}

/** Calm water seen from above (the iph.so homepage hero, hero.ts): a wide, shallow pool with
 * the open sea beyond all four sides, so water fills the frame whatever its shape, under a
 * swell too small to read as waves -- just enough to keep the surface alive. Pushes and drops
 * ripple out across it, as caustics on the dark bed just below (0.2 m of clear water). */
export function calmWater(cellsPerMeter: number = 32, targetCfl: number = 4): Scene {
  const [L, H, W] = [4.4, 0.4, 2.5];
  const level = 0.2;
  return {
    name: "calm water",
    domain: [L, H, W],
    cellsPerMeter,
    liquid: [{ min: [0, 0, 0], max: [L, level, W] }],
    gravity: 9.81,
    targetCfl,
    sea: {
      level,
      floor: 0.0,
      sides: { x0: true, x1: true, z0: true, z1: true },
      waves: { height: 0.012, period: 0.9, zone: 0.45, direction: 0.6, spread: 6 },
    },
    glass: [],
    // Straight down (as near as the camera goes), the tank's long side across the screen.
    view: { target: [L / 2, level, W / 2], yaw: 0, pitch: 1.45, distance: 3.1 },
    look: "night",
  };
}

/** MAC grid layout: cell counts, and where each velocity component's faces live in the
 * single packed face array (u faces, then v, then w). */
export interface GridLayout {
  nx: number;
  ny: number;
  nz: number;
  dx: number;
  numCells: number;
  offV: number;
  offW: number;
  numFaces: number;
}

export function gridLayout(scene: Scene): GridLayout {
  const [lx, ly, lz] = scene.domain;
  const nx = Math.max(2, Math.round(lx * scene.cellsPerMeter));
  const ny = Math.max(2, Math.round(ly * scene.cellsPerMeter));
  const nz = Math.max(2, Math.round(lz * scene.cellsPerMeter));
  // Cells are exactly cubic: dx is taken from x, and the domain snaps to nx*dx etc.
  const dx = lx / nx;
  const numU = (nx + 1) * ny * nz;
  const numV = nx * (ny + 1) * nz;
  const numW = nx * ny * (nz + 1);
  const numCells = nx * ny * nz;
  return {
    nx,
    ny,
    nz,
    dx,
    numCells,
    offV: numU,
    offW: numU + numV,
    numFaces: numU + numV + numW,
  };
}

export const PARTICLES_PER_CELL = 8;

/** xorshift32 in [0, 1) -- seeding only needs cheap, reproducible, well-spread numbers. */
function xorshift32(seed: number): () => number {
  let state = seed >>> 0 || 1;
  return () => {
    state ^= state << 13;
    state >>>= 0;
    state ^= state >>> 17;
    state ^= state << 5;
    state >>>= 0;
    return state / 4294967296;
  };
}

const fields = new WeakMap<SolidSpec, SolidField>();
/** The scene's solids as a signed distance field (built once per scene), or null. */
export function solidOf(scene: Scene): SolidField | null {
  if (!scene.solid) return null;
  let field = fields.get(scene.solid);
  if (!field) fields.set(scene.solid, (field = solidField(scene.solid)));
  return field;
}

/** Whether p is inside one of the scene's solids. */
export function insideSolid(scene: Scene, p: readonly [number, number, number]): boolean {
  const field = solidOf(scene);
  return field !== null && field.sdf(p) < 0;
}

/** Per cell (x fastest): 1 where the scene seeds liquid -- the cell centre inside a liquid
 * box, and the cell not wholly solid (seedParticles skips the particles that would land in
 * the solid part of one partly solid). */
export function liquidCells(scene: Scene, grid: GridLayout): Uint8Array {
  const { dx } = grid;
  const mask = new Uint8Array(grid.numCells);
  // The cells whose centres (i + 0.5) dx lie in [lo, hi) along one axis: estimated, then
  // settled with that exact comparison, so the edges match a per-cell test bit for bit.
  const span = (lo: number, hi: number, n: number): [number, number] => {
    const inside = (i: number) => (i + 0.5) * dx >= lo && (i + 0.5) * dx < hi;
    let a = Math.max(0, Math.min(n, Math.ceil(lo / dx - 0.5)));
    while (a > 0 && inside(a - 1)) a--;
    while (a < n && !inside(a)) a++;
    let b = Math.max(a, Math.min(n, Math.ceil(hi / dx - 0.5)));
    while (b > a && !inside(b - 1)) b--;
    while (b < n && inside(b)) b++;
    return [a, b];
  };
  for (const box of scene.liquid) {
    const [i0, i1] = span(box.min[0], box.max[0], grid.nx);
    const [j0, j1] = span(box.min[1], box.max[1], grid.ny);
    const [k0, k1] = span(box.min[2], box.max[2], grid.nz);
    if (i0 >= i1) continue;
    for (let k = k0; k < k1; k++) for (let j = j0; j < j1; j++) mask.fill(1, i0 + grid.nx * (j + grid.ny * k), i1 + grid.nx * (j + grid.ny * k));
  }
  if (scene.solid) {
    const solid = solidCells(scene, grid);
    for (let c = 0; c < grid.numCells; c++) if (solid[c]) mask[c] = 0;
  }
  return mask;
}

/** Seeds PARTICLES_PER_CELL particles per liquid cell (liquidCells), stratified (one per
 * 2x2x2 subcell, jittered within it) -- evenly spread with no grid-aligned sampling pattern --
 * skipping the cells `skip` marks (the narrow band's deep liquid, carried on the grid).
 * Returns vec4 positions (xyz + time residual 0, see stflip.jitterStep) and vec4 velocities
 * (the scene's initial velocity, else zero). */
export function seedParticles(
  scene: Scene,
  grid: GridLayout,
  seed: number = 1,
  liquid: Uint8Array = liquidCells(scene, grid),
  skip?: Uint8Array,
): { positions: Float32Array; velocities: Float32Array } {
  const rand = xorshift32(seed);
  const { dx } = grid;
  const half = dx / 2;
  const field = solidOf(scene);
  const seeded = (c: number) => liquid[c] === 1 && skip?.[c] !== 1;
  // Counted first, to fill one Float32Array: high resolutions seed tens of millions of
  // particles, far past what a growing JS number[] handles comfortably.
  let cells = 0;
  for (let c = 0; c < grid.numCells; c++) if (seeded(c)) cells++;
  const positions = new Float32Array(cells * PARTICLES_PER_CELL * 4);
  let n = 0;
  let c = 0;
  for (let k = 0; k < grid.nz; k++) {
    for (let j = 0; j < grid.ny; j++) {
      for (let i = 0; i < grid.nx; i++, c++) {
        if (!seeded(c)) continue;
        for (let s = 0; s < PARTICLES_PER_CELL; s++) {
          const sx = s & 1;
          const sy = (s >> 1) & 1;
          const sz = (s >> 2) & 1;
          const x = i * dx + (sx + rand()) * half;
          const y = j * dx + (sy + rand()) * half;
          const z = k * dx + (sz + rand()) * half;
          if (field && field.sdf([x, y, z]) < 0) continue;
          positions[n++] = x;
          positions[n++] = y;
          positions[n++] = z;
          positions[n++] = 0;
        }
      }
    }
  }
  // (Particles skipped inside solids leave the end of the array unused.)
  const seededPositions = n < positions.length ? positions.slice(0, n) : positions;
  const velocities = new Float32Array(seededPositions.length);
  if (scene.initialVelocity) {
    for (let p = 0; p < seededPositions.length; p += 4) {
      velocities.set(scene.initialVelocity.at([seededPositions[p]!, seededPositions[p + 1]!, seededPositions[p + 2]!]), p);
    }
  }
  return { positions: seededPositions, velocities };
}

/** Explicit surface tension is stable only for steps below the capillary-wave limit of
 * Brackbill et al. (1992): dt <= sqrt(rho_avg * dx^3 / (2 pi sigma)), with rho_avg the mean of
 * the two phases' densities (relative to the liquid; sigma here is sigma / rho_liquid). */
export function capillaryStep(surfaceTension: number, dx: number, airDensity: number = 0): number {
  if (surfaceTension <= 0) return Infinity;
  return Math.sqrt((0.5 * (1 + airDensity) * dx ** 3) / (2 * Math.PI * surfaceTension));
}

/** Global adaptive step (Algorithm 1, lines 6-7): the largest step meeting the target CFL
 * for the current max speed (and `maxDt`, e.g. the capillary limit), then shrunk so the remaining frame time splits into equal
 * steps -- frame boundaries land exactly, and the step size changes gradually. */
export function chooseStep(frameRemaining: number, maxSpeed: number, targetCfl: number, dx: number, maxDt: number = Infinity): number {
  const cflStep = (targetCfl * dx) / Math.max(maxSpeed, 1e-6);
  const dt = Math.min(frameRemaining, cflStep, maxDt);
  return frameRemaining / Math.ceil(frameRemaining / dt - 1e-9);
}

/** A still pool filling the tank to `depth`: the correct answer is that nothing moves, ever.
 * Pressure must exactly balance gravity every step -- any spurious current here is solver
 * error, not physics (the standard hydrostatic sanity check for a free-surface solver). */
export function stillPool(cellsPerMeter: number = 32, targetCfl: number = 4, depth: number = 0.4): Scene {
  return {
    name: "still pool",
    domain: [1.5, 1.0, 1.0],
    cellsPerMeter,
    liquid: [{ min: [0, 0, 0], max: [1.5, depth, 1.0] }],
    gravity: 9.81,
    targetCfl,
  };
}

/** Two columns released from opposite ends of the tank; they meet in the middle and throw
 * up a tall central splash. */
export function doubleDamBreak(cellsPerMeter: number = 32, targetCfl: number = 4): Scene {
  return {
    name: "double dam break",
    domain: [3.22, 1.0, 1.0],
    cellsPerMeter,
    liquid: [
      { min: [0, 0, 0], max: [0.7, 0.6, 1.0] },
      { min: [2.52, 0, 0], max: [3.22, 0.6, 1.0] },
    ],
    gravity: 9.81,
    targetCfl,
  };
}

/** The paper's glugging test (Sec. 4.8, Fig. 23), with L = 1 m: two sealed containers with a
 * 0.5L-square footprint, stacked and joined by a pipe of radius and length 0.05L. The upper one
 * starts nearly full of water. Water can only leave if air bubbles up through the same pipe
 * to take its place -- the glug -- which is why it needs two-phase flow: with air as empty
 * space the water would simply pour through. */
export function glugging(cellsPerMeter: number = 80, targetCfl: number = 4): Scene {
  const side = 0.5;
  const slab: [number, number] = [0.45, 0.5];
  const pipe = { center: [side / 2, side / 2] as [number, number], radius: 0.05 };
  return {
    name: "glugging",
    domain: [side, 1.0, side],
    cellsPerMeter,
    liquid: [{ min: [0, slab[1], 0], max: [side, 0.93, side] }],
    gravity: 9.81,
    targetCfl,
    // Real air/water: 1.2 kg/m^3 over 1000 kg/m^3. The multigrid pressure solve handles the
    // ~800:1 contrast (converges to r.z 1e-10 within the per-step budget).
    airDensity: 0.0012,
    pressureIterations: 30,
    // Stronger than the default: splashes in the lower tank trap air as a ~40%-dense foam that
    // the two-phase solve cannot separate on its own (see volumeCorrectionSource). At 0.3 the
    // puddle settles to ~6-7 particles per cell (from ~3), with drainage unchanged (~10% by
    // t = 9 s); higher gains measured no denser.
    densityCorrection: 0.3,
    // Grid-scale surface tension (capillary length ~2 cells): keeps rising air in coherent,
    // rounded bubbles instead of fragmenting into 1-2-cell pockets. Much stronger (0.015)
    // holds the water over the hole entirely -- the finger-over-a-straw effect.
    surfaceTension: 0.005,
    // The slab between the containers (past the tank walls, so the walls meet it flush), the
    // pipe cut through it.
    solid: {
      shapes: [{ kind: "box", min: [-0.1, slab[0], -0.1], max: [side + 0.1, slab[1], side + 0.1] }],
      holes: [{ kind: "cylinder", center: pipe.center, radius: pipe.radius, y0: slab[0] - 0.1, y1: slab[1] + 0.1 }],
    },
    glass: [
      { kind: "box", min: [0, 0, 0], max: [side, slab[0], side] },
      { kind: "box", min: [0, slab[1], 0], max: [side, 1.0, side] },
      { kind: "cylinder", center: pipe.center, radius: pipe.radius, y0: slab[0], y1: slab[1] },
    ],
  };
}

/** The paper's large whirlpool (Sec. 4.9, Figs. 1 and 22): a 200 x 200 x 80 m tank with a
 * cylindrical outflow pipe (diameter 20 m, length 10 m) centred in its floor, the water set
 * spinning as a solid body about the vertical axis at omega0 = 0.1 rad/s. Draining through
 * the pipe winds it into a spiralling vortex, and the flat side walls -- the rotation does
 * not fit the square tank -- throw up large gravity waves.
 *
 * Built as a 1:100 Froude-scaled model, so it sits at the size the app's camera, hand and
 * rendering are tuned for: lengths x 1/100, same gravity, so times x 1/10 and omega0 x 10
 * (1 rad/s). With no viscosity or surface tension in play the flow is the same, at 10x
 * speed: a second here is ten seconds of the real whirlpool. The paper does not give the
 * water depth; 3/4 of the tank's height (60 m full-scale) is a guess. */
export function whirlpool(cellsPerMeter: number = 32, targetCfl: number = 4): Scene {
  const side = 2.0;
  const height = 0.8;
  const depth = 0.6;
  const pipe = { radius: 0.1, length: 0.1 };
  const omega = 1.0;
  const c = side / 2;
  // The bottom of the pipe drains: particles below this height are removed.
  const drainTop = 0.04;
  const inPipe = (x: number, z: number) => (x - c) ** 2 + (z - c) ** 2 <= pipe.radius ** 2;
  return {
    name: "whirlpool",
    domain: [side, pipe.length + height, side],
    cellsPerMeter,
    liquid: [{ min: [0, 0, 0], max: [side, pipe.length + depth, side] }],
    gravity: 9.81,
    targetCfl,
    initialVelocity: {
      at: ([x, , z]) => [omega * (z - c), 0, -omega * (x - c)],
      wgsl: `fn sceneInitialVelocity(p: vec3f) -> vec3f { return vec3f(${omega} * (p.z - ${c}), 0.0, -${omega} * (p.x - ${c})); }`,
    },
    // The tank's floor, the outflow pipe bored through it.
    solid: {
      shapes: [{ kind: "box", min: [-0.1, -0.1, -0.1], max: [side + 0.1, pipe.length, side + 0.1] }],
      holes: [{ kind: "cylinder", center: [c, c], radius: pipe.radius, y0: -0.2, y1: pipe.length + 0.1 }],
    },
    sink: {
      test: ([x, y, z]) => y < drainTop && inPipe(x, z),
      wgsl: `fn sceneSink(p: vec3f) -> bool { return p.y < ${drainTop}; }`,
    },
    glass: [
      { kind: "box", min: [0, pipe.length, 0], max: [side, pipe.length + height, side] },
      { kind: "cylinder", center: [c, c], radius: pipe.radius, y0: 0, y1: pipe.length },
    ],
  };
}

/** A tsunami (V-3's hero sim; Tide's own scene, no real place): a long wave crosses a shallow
 * bay, steepens up a sloped shore over a sea wall and runs into a small harbour town of plain
 * blocks -- two streets running inland, rows of blocks between them, low sheds on the front --
 * and on out of the far end, which is open (the town goes on past the simulated part). Hills
 * close the bay on both sides, so the tank's side walls sit in land above the water. Roughly
 * 1:50: the bay is 0.3 m deep (15 m), the wave 0.22 m high (11 m), the blocks 0.28-0.65 m
 * (5-11 storeys).
 *
 * A tsunami is long beside the depth: the wave starts as a raised plateau of water from the back
 * wall to `front`, its face a tanh `frontWidth` wide, built from stacked boxes (the liquid is
 * boxes; their steps are a cell high at film detail and wash out at once). It moves shoreward at
 * the long-wave speed c eta / (h + eta), c = sqrt(g (h + A)), so it runs as one wave rather than
 * collapsing both ways. Full FLIP at 78 cells/m (detail 3.25) holds ~20M particles
 * (films/hero/tsunami.json). */
export function tsunami(cellsPerMeter: number = 24, targetCfl: number = 4): Scene {
  const [L, H, W] = [10.0, 1.3, 3.0];
  const level = 0.3;
  const amplitude = 0.22;
  const front = 3.2;
  const frontWidth = 0.5;
  const speed = Math.sqrt(9.81 * (level + amplitude));
  const eta = (x: number) => amplitude * 0.5 * (1 - Math.tanh((x - front) / frontWidth));
  // The wave as stacked boxes: layer i (of `layers`) runs from the back wall to where eta
  // falls to its middle.
  const layers = 8;
  const wave: Box[] = [];
  for (let i = 0; i < layers; i++) {
    const reach = front + frontWidth * Math.atanh(1 - (2 * (i + 0.5)) / layers);
    wave.push({ min: [0, level + (amplitude * i) / layers, 0], max: [reach, level + (amplitude * (i + 1)) / layers, W] });
  }
  const f = (v: number) => (Number.isInteger(v) ? `${v}.0` : `${v}`);
  // The shore: a flat bay floor, a 1:7.5 slope, the town's ground 0.1 m above the bay; hills
  // down both sides.
  const ground = 0.4;
  const terrain: Terrain = {
    alongX: [
      [-4, 0.0],
      [4.0, 0.0],
      [7.0, ground],
      [L + 6, ground + 0.02],
    ],
    alongZ: [
      [-1.6, 0.6],
      [0.02, 0.36],
      [0.35, 0.0],
      [W - 0.35, 0.0],
      [W - 0.02, 0.36],
      [W + 1.6, 0.6],
    ],
    ripple: { amplitude: 0.006, wavelength: 0.7 },
    extent: { min: [-8, -8], max: [L + 20, W + 8] },
  };
  const shapes: SolidShape[] = [{ kind: "terrain", terrain, material: "sand" }];
  // A sea wall along the front, then the town.
  shapes.push({ kind: "box", min: [6.95, 0, -0.2], max: [7.1, ground + 0.06, W + 0.2], round: 0.01, material: "concrete" });
  const streetsZ: [number, number][] = [
    [0.85, 1.12],
    [1.88, 2.15],
  ];
  const rows: [number, number][] = [
    [7.45, 8.25],
    [8.55, 9.35],
    [9.65, L + 4],
  ];
  const blocksZ: [number, number][] = [
    [-0.2, streetsZ[0]![0]],
    [streetsZ[0]![1], streetsZ[1]![0]],
    [streetsZ[1]![1], W + 0.2],
  ];
  // [height above ground, material] by row, then by block across.
  const heights: [number, MaterialKey][][] = [
    [[0.32, "plaster"], [0.45, "brick"], [0.28, "plaster"]],
    [[0.55, "brick"], [0.3, "concrete"], [0.62, "brick"]],
    [[0.4, "plaster"], [0.65, "brick"], [0.36, "plaster"]],
  ];
  rows.forEach(([x0, x1], r) =>
    blocksZ.forEach(([z0, z1], b) => {
      const [h, material] = heights[r]![b]!;
      // (Ground rises toward the hills: blocks stand from below it.)
      shapes.push({ kind: "box", min: [x0, 0, z0 + 0.04], max: [x1, ground + 0.4 + h, z1 - 0.04], round: 0.01, material });
    }),
  );
  // Low sheds on the front, between the sea wall and the first row.
  for (const z of [0.55, 1.35, 1.6, 2.35])
    shapes.push({ kind: "box", min: [7.18, 0, z], max: [7.36, ground + 0.07, z + 0.16], round: 0.005, material: "concrete" });
  return {
    name: "tsunami",
    domain: [L, H, W],
    cellsPerMeter,
    liquid: [{ min: [0, 0, 0], max: [6.6, level, W] }, ...wave],
    gravity: 9.81,
    targetCfl,
    initialVelocity: {
      at: ([x, y]) => (y < level + eta(x) + 0.02 ? [(speed * eta(x)) / (level + eta(x)), 0, 0] : [0, 0, 0]),
      wgsl: `fn sceneInitialVelocity(p: vec3f) -> vec3f {
  let e = ${f(amplitude * 0.5)} * (1.0 - tanh((p.x - ${f(front)}) / ${f(frontWidth)}));
  return vec3f(${f(speed)} * e / (${f(level)} + e), 0.0, 0.0);
}`,
    },
    solid: { shapes },
    open: { x1: true },
    glass: [],
    // From off the shore, across the wave to the town front.
    view: { target: [6.4, 0.4, 1.5], yaw: -1.1, pitch: 0.3, distance: 4.6 },
    look: "lagoon",
  };
}

export const SCENES = {
  dambreak: { label: "Dam break", build: damBreak },
  double: { label: "Double dam break", build: doubleDamBreak },
  pool: { label: "Still pool", build: stillPool },
  glug: { label: "Glugging (two-phase)", build: glugging },
  dambreakAir: { label: "Dam break in air (two fluids)", build: damBreakAir },
  splash: { label: "Splash into a pool (two fluids)", build: splash },
  whirlpool: { label: "Whirlpool", build: whirlpool },
  flood: { label: "Flooded street", build: flood },
  lagoon: { label: "Lagoon", build: lagoon },
  calm: { label: "Calm water (from above)", build: calmWater },
  ocean: { label: "Open ocean", build: openOcean },
  tsunami: { label: "Tsunami", build: tsunami },
} as const;
export type SceneKey = keyof typeof SCENES;

/** Particles for a ball of liquid (same density and stratified sampling as seedParticles),
 * clipped to the tank: PARTICLES_PER_CELL per dx^3 of the sphere's volume. Returned as vec4
 * positions (time residual 0) and vec4 velocities (all `velocity`, w = 0). */
export function seedBall(
  center: readonly [number, number, number],
  radius: number,
  velocity: readonly [number, number, number],
  grid: GridLayout,
  maxCount: number,
  seed: number = (Math.random() * 0xffffffff) >>> 0,
  isSolid?: (p: readonly [number, number, number]) => boolean,
): { positions: Float32Array; velocities: Float32Array } {
  const rand = xorshift32(seed);
  const half = grid.dx / 2;
  const domain = [grid.nx * grid.dx, grid.ny * grid.dx, grid.nz * grid.dx];
  const lo = center.map((c) => Math.max(0, Math.floor((c - radius) / half)));
  const hi = center.map((c, a) => Math.min(Math.floor(domain[a]! / half) - 1, Math.floor((c + radius) / half)));
  const pos: number[] = [];
  fill: for (let k = lo[2]!; k <= hi[2]!; k++) {
    for (let j = lo[1]!; j <= hi[1]!; j++) {
      for (let i = lo[0]!; i <= hi[0]!; i++) {
        if (pos.length / 4 >= maxCount) break fill;
        const x = (i + rand()) * half;
        const y = (j + rand()) * half;
        const z = (k + rand()) * half;
        if ((x - center[0]) ** 2 + (y - center[1]) ** 2 + (z - center[2]) ** 2 > radius * radius) continue;
        if (isSolid?.([x, y, z])) continue;
        pos.push(x, y, z, 0);
      }
    }
  }
  const positions = new Float32Array(pos);
  const velocities = new Float32Array(positions.length);
  for (let p = 0; p < velocities.length; p += 4) {
    velocities[p] = velocity[0];
    velocities[p + 1] = velocity[1];
    velocities[p + 2] = velocity[2];
  }
  return { positions, velocities };
}

/** Per cell (x fastest): 1 for the scene's wholly solid cells -- all eight corners inside a
 * solid, as the kernels' isSolidCell has it. */
export function solidCells(scene: Scene, grid: GridLayout): Uint8Array {
  const mask = new Uint8Array(grid.numCells);
  const field = solidOf(scene);
  if (!field) return mask;
  const { nx, ny, nz, dx } = grid;
  // The field at every grid node once, then each cell from its corners.
  const inside = new Uint8Array((nx + 1) * (ny + 1) * (nz + 1));
  let n = 0;
  for (let k = 0; k <= nz; k++) for (let j = 0; j <= ny; j++) for (let i = 0; i <= nx; i++, n++) inside[n] = field.sdf([i * dx, j * dx, k * dx]) < 0 ? 1 : 0;
  const node = (i: number, j: number, k: number) => inside[i + (nx + 1) * (j + (ny + 1) * k)]!;
  let c = 0;
  for (let k = 0; k < nz; k++)
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < nx; i++, c++) {
        let all = 1;
        for (let q = 0; q < 8 && all; q++) all = node(i + (q & 1), j + ((q >> 1) & 1), k + (q >> 2));
        mask[c] = all;
      }
  return mask;
}

/** WGSL `fn sceneLiquid(p: vec3f) -> bool`: inside one of the scene's starting liquid boxes
 * (the GPU twin of liquidCells' box test, used to seed on the GPU). */
export function liquidWgsl(scene: Scene): string {
  const f = (v: number) => (Number.isInteger(v) ? `${v}.0` : `${v}`);
  const boxes = scene.liquid.map((b) => `(all(p >= vec3f(${b.min.map(f).join(", ")})) && all(p < vec3f(${b.max.map(f).join(", ")})))`);
  return `fn sceneLiquid(p: vec3f) -> bool { return ${boxes.join(" || ") || "false"}; }`;
}
