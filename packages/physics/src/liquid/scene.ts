import type { Sea } from "./sea.js";
import type { HullImpact } from "./whitewater.js";
import { boxBody, vesselBody, type BodySpec } from "./bodies.js";
import { TRAWLER, Vessel, type VesselSpec } from "../rigid/vessel";
import { profileAt, solidField, terrainHeight, type MaterialKey, type SolidField, type SolidShape, type SolidSpec, type Terrain } from "./solids.js";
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
  /** The scene's length scale against the ~1 m tanks most scenes are (default 1): a scene at full
   * scale, tens of metres across, is ~20-50. Scales the white water's tuning by Froude
   * similarity (whitewater.ts WhitewaterTuning). */
  scale?: number;
  /** The white water's ring capacity (particles), over whitewaterCapacity's default (which stops at 4M):
   * a film-scale sim whose surface churns more than that keeps its foam from being recycled early. */
  whitewaterSlots?: number;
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
  /** Narrow band: particle room as a multiple of the band's seeded count, if not the solver's
   * BAND_HEADROOM (made for a collapsing column, whose surface grows several times over). A sea's
   * surface grows far less, and every particle slot costs memory and cache. */
  bandHeadroom?: number;
  /** Pressure-solve iterations, if this scene needs more than the default. */
  pressureIterations?: number;
  /** A particle's speed is capped at this (m/s) after each grid-to-particle transfer. Omitted: no cap.
   * A backstop for a scene whose flow never comes near it: a few particles wedged between moving bodies and
   * the solids reached 24-1400 m/s in the harbour tsunami, and the CFL step, paced by the fastest particle,
   * shrank to 3e-5 s -- a frame that never finished. */
  speedLimit?: number;
  /** The longest step (s), whatever the CFL step allows. Omitted: none (but the capillary limit). A film's preroll
   * is one long advance, paced by the CFL step alone: for a scene whose flow forms in it (the tsunami's bore), this
   * holds it to the steps its frames take. */
  maxStep?: number;
  /** Two-way coupled hulls' impact sheet (whitewater.ts HullImpact): true for its defaults, or its settings.
   * Omitted: off (hull spray alone). */
  hullImpact?: HullImpact | boolean;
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
  /** Render-only set dressing (see Dressing). */
  dressing?: Dressing;
  /** Rigid bodies moving in the liquid and moved by it (bodies.ts: two-way coupling). */
  bodies?: BodySpec[];
  /** The bodies land on and knock against the scene's solids too (solids.ts solidStatics), not only the
   * tank's floor and walls. */
  bodiesHitSolids?: boolean;
  /** The rigid world's longest step (s; bodies.ts BodyCoupling.maxRigidStep): bodies at rest on the set or on
   * each other need it short. Default: one rigid step per fluid step. */
  bodyMaxStep?: number;
}

/** Set dressing for the path tracer: real-size meshes (@stonelab/render pathtrace/mesh.ts dressingPlacements)
 * placed over the solids that stand in for them in the sim. Positions are the scene's metres; `scale` is scene
 * metres per real metre (a 1:50 model: 0.02). The sim never sees it. */
export interface Dressing {
  scale: number;
  /** A building over a solid box: footprint [x0, z0, x1, z1] and base and top heights (scene m). yaw 0: its
   * front (the windowed faces) on +z and its right side on +x; 90: front on +x, right side on -z. `render`
   * 0..1 paints the brick. */
  buildings?: { footprint: [number, number, number, number]; base: number; top: number; yaw: 0 | 90; seed: number; render?: number }[];
  /** A 40 ft container: its footprint's centre (x, z), the height it stands at, turn (degrees), paint. */
  containers?: { at: [number, number]; lift: number; yaw: number; color: [number, number, number]; seed: number }[];
  /** A gantry crane at `at` (its quay edge, scene m), its size in real metres (render geometry/harbour.ts). */
  cranes?: { at: [number, number, number]; legX: [number, number]; legZ: number; height: number; boom: [number, number]; color: [number, number, number] }[];
  /** Trees: where each stands (scene m, on the ground) and its height (real m). */
  trees?: { at: [number, number, number]; height: number }[];
  /** Harbour lights: foot (scene m), the tower's height and foot radius (real m), the band colour. */
  lighthouses?: { at: [number, number, number]; height: number; radius: number; bands: [number, number, number] }[];
  /** Debris the flood carries: what to draw for scene body `body` (its pose each frame from the sim). A box body's
   * centre is its box's; a container is 40 ft, a car is drawn to fit the box, a boat is `HARBOUR_BOAT`'s hull
   * at real size (scaled into the scene), its box from the keel to the deck. */
  debris?: { body: number; kind: "container" | "car" | "boat"; color: [number, number, number]; seed: number }[];
}

/** How a Dressing building is drawn (@stonelab/render pathtrace/mesh.ts dressingPlacements), in real metres: its
 * walls `outset` outside its footprint, its parapet's top at `top` exactly, the roof `roofDrop` under that, the
 * parapet `parapet` thick. The solids under a building are the drawn building's (dressedBuildingSolids): water
 * pressed against a solid's face meant to be the facade was drawn `outset` inside it, and water over a roof
 * under the drawn one sank into it (the street cache-street: 2% of its particles inside drawn buildings). */
export const DRESSED_BUILDING = { outset: 0.6, roofDrop: 1.0, parapet: 0.3 } as const;

/** The solids of a drawn building (DRESSED_BUILDING): a box from the ground's foot (y = 0) to its roof, over its
 * footprint grown by the outset, and its parapet up to `top` (at least `minWall` thick, so the solver's cells see
 * it). `across`: the footprint's extent across, if the solid runs further than the drawn building (past the
 * tank's sides, where nothing is drawn). */
export function dressedBuildingSolids(
  b: NonNullable<Dressing["buildings"]>[number],
  scale: number,
  minWall: number,
  material: MaterialKey,
  across?: [number, number],
): SolidShape[] {
  const o = DRESSED_BUILDING.outset * scale;
  const roof = b.top - DRESSED_BUILDING.roofDrop * scale;
  const t = Math.max(DRESSED_BUILDING.parapet * scale, minWall);
  const [z0, z1] = across ?? [b.footprint[1], b.footprint[3]];
  const lo: [number, number, number] = [b.footprint[0] - o, 0, z0 - o];
  const hi: [number, number, number] = [b.footprint[2] + o, roof, z1 + o];
  const wall = (min: [number, number, number], max: [number, number, number]): SolidShape => ({ kind: "box", min, max, material, hidden: true });
  return [
    wall(lo, hi),
    wall([lo[0], roof, lo[2]], [lo[0] + t, b.top, hi[2]]),
    wall([hi[0] - t, roof, lo[2]], [hi[0], b.top, hi[2]]),
    wall([lo[0], roof, lo[2]], [hi[0], b.top, lo[2] + t]),
    wall([lo[0], roof, hi[2] - t], [hi[0], b.top, hi[2]]),
  ];
}

/** A harbour's small fishing boat (rigid/vessel.ts lines, real metres): drawn for the tsunami's boats. */
export const HARBOUR_BOAT: VesselSpec = {
  length: 14,
  beam: 4.6,
  depth: 2.4,
  draft: 1.4,
  sheerFwd: 1.0,
  sheerAft: 0.3,
  bilge: 0.8,
  rake: 1.4,
  forefoot: 1.0,
  sternRise: 0.5,
  transom: 0.7,
  forecastle: { from: 0.2, height: 1.0 },
  house: [{ x0: 0.5, x1: 4.2, width: 3.4, height: 2.2 }],
  gm: 0.6,
  waterDensity: 1000,
};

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

/** A storm at sea, at full scale: a window 96 m long (along the waves) by 48 m onto a high,
 * wind-driven sea -- 4.5 m significant wave height, a 7 s peak period (about 65 m from crest to
 * crest), a broad spread of directions, and a 24 m/s gale behind it (whitewater.ts whitecaps) --
 * steep enough that crests break. The camera looks upwind along the window, into the oncoming sea,
 * so its far seam with the open sea lies 70 m off and more, behind crests and haze. The window
 * roams (sea.ts); the open sea beyond it is drawn to the horizon. 11 m of water under it keeps the
 * peak waves near deep water (k d ~ 1.05), and 11 m of air over it clears their crests and spray
 * (with less, crests that reached the tank's lid stuck there as pillars). The narrow band carries
 * the deep water on the grid, so the depth costs cells, not particles. At its own resolution
 * (4 cells/m) it is a lookdev sim; films run it at detail 2. */
export function stormSea(cellsPerMeter: number = 4, targetCfl: number = 4): Scene {
  // A long window down the waves' way: the peak wave is ~150 m long at this depth, the camera low in it.
  const [L, H, W] = [160, 34, 44];
  const level = 16;
  return {
    name: "storm sea",
    domain: [L, H, W],
    cellsPerMeter,
    scale: 30,
    liquid: [{ min: [0, 0, 0], max: [L, level, W] }],
    gravity: 9.81,
    targetCfl,
    // (full scale: surface tension is nothing at these cell sizes)
    surfaceTension: 0,
    // The band grew 1.55x in 24 s at its own resolution (npm run ocean-drift -- --scene=storm).
    bandHeadroom: 2.5,
    sea: {
      level,
      floor: 0.0,
      sides: { x0: true, x1: true, z0: true, z1: true },
      bed: false,
      roam: true,
      // Choppy (the swell alone is gentle: its slopes past 15 degrees only 5% of the time), its
      // zone's crests settled, and the zone itself drawn as the open sea.
      // A full gale's sea (Hs 8 m, Tp 10.5 s, 28 m/s): crests 5-9 m over the still level, the domain
      // clearing them by 9 m.
      // Its zones: long where the waves come in and go out (60 m, 50 m: a third of the peak wavelength),
      // 16 m along the sides, their forcing rising as the square of the depth into them (profile 2). With
      // 10 m zones and the steep Jacobsen profile (3.5) the interior's Hs was ~0.45 of the analytic;
      // now 1.12 here, 1.04 in stormShip's wider tank (npm run sea-height, 3 cells/m, 40-160 s). (Profile
      // 1 forces harder and overshoots as the run goes on: 1.25, 1.19.)
      waves: { height: 8, period: 10.5, zone: 60, zoneSides: [60, 50, 16, 16], zoneProfile: 2, direction: 0, spread: 4, peakedness: 3.3, components: 32, wind: 28, seed: 7, chop: 2.2, settle: 1, seam: 12, seamSides: [60, 12, 12, 12] },
    },
    glass: [],
    // Low, looking upwind along the window into the oncoming sea.
    view: { target: [100, level, W / 2], yaw: Math.PI / 2, pitch: 0.14, distance: 40 },
    look: "storm",
  };
}

/** A box floating in a still tank (two-way coupling's first check, bodies.ts): 1 x 0.5 x 0.8 m at half
 * the water's density, let go 0.15 m above where it floats. It bobs and settles at half its height under
 * water, 0.25 m. */
export function floatingBox(cellsPerMeter: number = 32, targetCfl: number = 4): Scene {
  const [L, H, W] = [3.0, 1.6, 2.4];
  const level = 1.0;
  return {
    name: "floating box",
    domain: [L, H, W],
    cellsPerMeter,
    liquid: [{ min: [0, 0, 0], max: [L, level, W] }],
    gravity: 9.81,
    targetCfl,
    bodies: [boxBody("box", [0.5, 0.25, 0.4], 500, [L / 2, level + 0.15, W / 2])],
    view: { target: [L / 2, level, W / 2], yaw: 0.6, pitch: 0.35, distance: 3.6 },
  };
}

/** A dense box (2000 kg/m^3, 0.3 m across) dropped from 0.6 m above a pool: it splashes in and sinks to
 * the floor. */
export function droppedBox(cellsPerMeter: number = 40, targetCfl: number = 4): Scene {
  const [L, H, W] = [2.0, 1.6, 1.6];
  const level = 0.6;
  return {
    name: "dropped box",
    domain: [L, H, W],
    cellsPerMeter,
    liquid: [{ min: [0, 0, 0], max: [L, level, W] }],
    gravity: 9.81,
    targetCfl,
    bodies: [boxBody("box", [0.15, 0.15, 0.15], 2000, [L / 2, level + 0.6, W / 2], { rotation: [0.0998, 0.0499, 0.0, 0.9938] })],
    view: { target: [L / 2, level, W / 2], yaw: 0.6, pitch: 0.3, distance: 2.8 },
  };
}

/** The trawler (rigid/vessel.ts TRAWLER) let go in still water: it settles at its design draft (3.70 m),
 * level, and stays put. */
export function floatingShip(cellsPerMeter: number = 4, targetCfl: number = 4): Scene {
  const [L, H, W] = [72, 14, 28];
  const level = 8;
  const vessel = new Vessel(TRAWLER);
  return {
    name: "floating ship",
    domain: [L, H, W],
    cellsPerMeter,
    // (full scale, as the storm's: white water tuned by Froude similarity, and tests that build every
    // scene at a tank's resolution build this one at its own share of it)
    scale: 30,
    liquid: [{ min: [0, 0, 0], max: [L, level, W] }],
    gravity: 9.81,
    targetCfl,
    bodies: [vesselBody("trawler", vessel, [L / 2, W / 2], level, Math.PI)],
    view: { target: [L / 2, level, W / 2], yaw: 2.3, pitch: 0.2, distance: 60 },
  };
}

/** The storm sea (stormSea) with a ship in it: a 42 m stern trawler (rigid/vessel.ts TRAWLER) steaming
 * slowly head to sea, two-way coupled (bodies.ts) -- it rides the simulated waves, and its hull moves the
 * water: bow waves, green water over the forecastle, spray. The tank stops roaming (the film's window is
 * fixed) and is widened to keep the ship's wake off its sides. */
export function stormShip(cellsPerMeter: number = 4, targetCfl: number = 4): Scene {
  const base = stormSea(cellsPerMeter, targetCfl);
  const [L, H] = [base.domain[0], base.domain[1]];
  const W = 56;
  const level = base.sea!.level;
  const vessel = new Vessel(TRAWLER);
  // Bow towards -x: into the waves, which run along +x.
  const ship = vesselBody("trawler", vessel, [92, W / 2], level, Math.PI);
  // Head to sea, holding station mid-tank (the engine working against the waves' push; ~250 kN bollard
  // pull): a surge period of ~40 s, near critically damped.
  ship.helm = {
    thrust: 80e3, at: [-TRAWLER.length / 2 + 3 - vessel.cg[0], 1.6 - vessel.cg[1], 0], heading: Math.PI, kp: 4e8, kd: 1.5e9,
    hold: { x: 92, z: W / 2, gain: 5e4, damping: 5e5, max: 250e3 },
  };
  return {
    ...base,
    name: "storm ship",
    domain: [L, H, W],
    liquid: [{ min: [0, 0, 0], max: [L, level, W] }],
    // (zones 18 m along the sides: 20 m of free water for the ship's 10 m beam. The renderer's seam -- where
    // it draws the open sea over the tank's water -- covers most of each zone: the zone's water is forced,
    // and makes no white water in its outer half, and the film's camera looks across the downwave one: drawn
    // as the sim's, it read as lumpy dark rubble.)
    // (a bigger set focused on the bow: at x=92, where the bow sits as the ship drifts in this sea, at 66.2 s
    // (6.2 s into the film): at 4 cells/m some 80 m^3 of green water comes over the forecastle 3.3-4 s into
    // the film. Focused at x=70 (round 5) the crest broke 20 m short of the bow and
    // no water came aboard; at t=67 the ship drifted 12 m further and missed it: the timing is touchy)
    sea: { ...base.sea!, roam: false, waves: { ...base.sea!.waves!, zoneSides: [60, 50, 18, 18], seamSides: [60, 40, 14, 14], focus: { at: [92, W / 2], t: 66.2, strength: 0.28 } } },
    bodies: [ship],
    // (the backstop on runaway particles: with the focused set breaking, a few hundred went past 30 m/s from
    // 23 s into the preroll, one reached 1e9 at 33 s and the CFL step never finished a frame. Nothing in this
    // sea is that fast: the peak waves run at gT/2pi = 16 m/s, a plunging jet near that, and a fall from the
    // domain's top lands at 26)
    speedLimit: 30,
    // (the bow slamming down after it rears out throws a sheet off the flare: whitewater.ts HullImpact)
    hullImpact: true,
    view: { target: [92, level + 2, W / 2], yaw: 2.3, pitch: 0.12, distance: 80 },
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

/** Whether (x, y, z) is inside one of the scene's bodies at their starting poses. */
export function insideBodies(scene: Scene, x: number, y: number, z: number): boolean {
  for (const b of scene.bodies ?? []) {
    const q = b.rotation ?? [0, 0, 0, 1];
    const [vx, vy, vz] = [x - b.position[0], y - b.position[1], z - b.position[2]];
    // into the body's frame: q^-1 v q
    const [qx, qy, qz, qw] = [-q[0], -q[1], -q[2], q[3]];
    const tx = 2 * (qy * vz - qz * vy), ty = 2 * (qz * vx - qx * vz), tz = 2 * (qx * vy - qy * vx);
    const bx = vx + qw * tx + (qy * tz - qz * ty), by = vy + qw * ty + (qz * tx - qx * tz), bz = vz + qw * tz + (qx * ty - qy * tx);
    if (b.shape.sdf(bx, by, bz) < 0) return true;
  }
  return false;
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
          if ((field && field.sdf([x, y, z]) < 0) || insideBodies(scene, x, y, z)) continue;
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
 * bay, steepens and breaks over a shoaling floor, overtops a breakwater and a quay, and runs into
 * a small harbour town -- a container apron and a gantry crane on the quay, two streets running
 * inland, rows of blocks between them -- and on out of the far end, which is open (the town goes
 * on past the simulated part). Steep green hills close the bay on both sides, higher than the
 * wave gets, so the tank's side walls stay hidden in them. Roughly 1:50: the bay is 0.3 m deep
 * (15 m), the wave 0.4 m high (20 m: it stands over the 5-storey front row), the blocks
 * 0.3-0.75 m (6-15 storeys), a container 0.05 m high, the lighthouse 0.38 m. At 1:50 motion at
 * real size plays at 1/sqrt(50) of sim speed (Froude): films/hero/tsunami.json's simSpeed.
 *
 * A tsunami is long beside the depth: the wave starts as a raised plateau of water from the back
 * wall to `front`, its face a tanh `frontWidth` wide, built from stacked boxes (the liquid is
 * boxes; their steps are a cell high at film detail and wash out at once). It moves shoreward at
 * the long-wave speed c eta / (h + eta), c = sqrt(g (h + A)), so it runs as one wave rather than
 * collapsing both ways. Full FLIP at 78 cells/m (detail 3.25) holds ~25M particles. */
/** The tsunami debris: small bodies (a car is three cells high at the hero's detail), so the drag force model
 * (bodies.ts) -- buoyancy under the simulated surface round each, bluff-body form drag, a little wave radiation
 * (FloatingHull's 3 m/s for a 42 m hull, Froude-scaled to the model and its smaller pieces) and skin friction --
 * and bounds only a blow-up should reach (model scale: 8 m/s is 57 m/s real, about twice the flood). */
const DEBRIS_FORCE = { force: "drag" as const, drag: { cd: 1.0, cf: 0.01, radiation: 0.3 } };
const DEBRIS_LIMITS = { speed: 8, spin: 40 };

/** Variants of the tsunami (film files' "sceneOptions"; the defaults are the scene as it was). */
export interface TsunamiOptions {
  /** The bay's still level (default 0.3), the wave's height over it (0.4), the width of its tanh face (0.35). */
  level?: number;
  amplitude?: number;
  frontWidth?: number;
  /** A submerged reef off the quay for the bore to trip over (a Terrain ridge): the bed rises off the shoal from x0
   * to `crest` (its height) at x1 and falls back to the shoal at the quay's foot. Unset: the plain shoal. */
  reef?: { x0: number; x1: number; crest: number };
  /** Simulate a window of the set only: x up to x1, y up to y1 (a drain its top two cells deep: water thrown that
   * high is gone, as through an open top, which a free surface can't have), z from
   * z0 to z1 (the tank's sides there are slip walls; the wave is the same all across the bay, so they stand as its
   * symmetry planes). The set moves by -z0 along z, so the window starts at the tank's z = 0 (cameras follow);
   * the bodies outside it are left out. */
  crop?: { x1?: number; y1?: number; z0?: number; z1?: number };
  /** Scene.whitewaterSlots. */
  whitewaterSlots?: number;
  /** Scene.bandHeadroom: the narrow band's particle room over its seeded count (the bore's band grows ~1.5x). */
  bandHeadroom?: number;
}

export function tsunami(cellsPerMeter: number = 24, targetCfl: number = 4, options: TsunamiOptions = {}): Scene {
  // (H: the run-up jets up the first facade reach ~1.3 m (65 m real); under a lid there they piled into a flat sheet
  // in frame. With room above them they arc and fall back.)
  const [L, H, W] = [10.0, 1.7, 3.0];
  const level = options.level ?? 0.3;
  const amplitude = options.amplitude ?? 0.4;
  const front = 2.6;
  const frontWidth = options.frontWidth ?? 0.35;
  const speed = Math.sqrt(9.81 * (level + amplitude));
  const eta = (x: number) => amplitude * 0.5 * (1 - Math.tanh((x - front) / frontWidth));
  // The wave as stacked boxes: layer i (of `layers`) runs from the back wall to where eta
  // falls to its middle.
  const layers = 12;
  const wave: Box[] = [];
  for (let i = 0; i < layers; i++) {
    const reach = front + frontWidth * Math.atanh(1 - (2 * (i + 0.5)) / layers);
    wave.push({ min: [0, level + (amplitude * i) / layers, 0], max: [reach, level + (amplitude * (i + 1)) / layers, W] });
  }
  const f = (v: number) => (Number.isInteger(v) ? `${v}.0` : `${v}`);
  // The bay floor shoals from 3.4 m to the quay (0.16 m of water at its foot), where the wave
  // breaks; the quay is a vertical wall up to the town's ground, 0.12 m (6 m) above the bay.
  const quay = 6.7;
  const ground = 0.42;
  const reef = options.reef;
  if (reef && !(reef.x0 > 3.4 && reef.x0 < reef.x1 && reef.x1 < quay)) throw new Error(`tsunami: the reef must lie between the shoal's start (3.4) and the quay (${quay})`);
  const terrain: Terrain = {
    alongX: [
      [-4, 0.0],
      [3.4, 0.0],
      [quay, 0.14],
      [L + 6, 0.2],
    ],
    // Hills up both sides, 0.95 at the tank's walls: above the wave's run-up.
    alongZ: [
      [-1.6, 1.2],
      [0.0, 0.95],
      [0.6, 0.0],
      [W - 0.6, 0.0],
      [W, 0.95],
      [W + 1.6, 1.2],
    ],
    mounds: [
      { x: 2.0, z: -0.2, radius: 0.7, height: 0.25 },
      { x: 4.6, z: W + 0.2, radius: 0.6, height: 0.2 },
      { x: 8.6, z: -0.1, radius: 0.8, height: 0.3 },
    ],
    ripple: { amplitude: 0.005, wavelength: 0.45 },
    extent: { min: [-8, -8], max: [L + 20, W + 8] },
  };
  if (reef) terrain.ridges = [{ x0: reef.x0, x1: reef.x1, x2: quay, height: reef.crest - profileAt(terrain.alongX, reef.x1) }];
  const shapes: SolidShape[] = [{ kind: "terrain", terrain, material: "grass" }];
  // The town's ground: a platform from the quay inland, with a parapet along its edge.
  shapes.push({ kind: "box", min: [quay, 0, -0.6], max: [L + 4, ground, W + 0.6], round: 0.005, material: "concrete" });
  shapes.push({ kind: "box", min: [quay, ground - 0.01, -0.6], max: [quay + 0.04, ground + 0.035, W + 0.6], round: 0.006, material: "concrete" });
  // A rubble breakwater out from the near hill, a lighthouse at its head.
  shapes.push({ kind: "box", min: [5.0, 0, -0.6], max: [5.26, 0.4, 1.15], round: 0.04, material: "rock" });
  shapes.push({ kind: "cylinder", center: [5.13, 1.04], radius: 0.05, y0: 0.35, y1: 0.78, material: "paint", hidden: true });
  // Container stacks on the apron, a row of containers across each (0.24 x 0.052 x 0.048 apiece,
  // a hand's gap between rows), and a gantry crane over the quay edge, its boom out over the water.
  const stacks: [number, number, number, MaterialKey][] = [
    [0.66, 3, 4, "containerRed"],
    [1.28, 2, 3, "containerBlue"],
    [2.3, 3, 4, "containerGreen"],
    [1.86, 1, 2, "containerRed"],
  ];
  const scale = 1 / 50;
  const dressing: Required<Dressing> = { scale, buildings: [], containers: [], cranes: [], trees: [], debris: [], lighthouses: [] };
  dressing.lighthouses.push({ at: [5.13, 0.35, 1.04], height: 0.43 / scale - 3.5, radius: 0.05 / scale, bands: [0.42, 0.04, 0.03] });
  const paints: Partial<Record<MaterialKey, [number, number, number][]>> = {
    containerRed: [[0.36, 0.07, 0.04], [0.42, 0.12, 0.05], [0.3, 0.05, 0.04]],
    containerBlue: [[0.05, 0.12, 0.3], [0.07, 0.18, 0.34], [0.12, 0.13, 0.16]],
    containerGreen: [[0.08, 0.22, 0.12], [0.5, 0.36, 0.1], [0.35, 0.36, 0.36]],
  };
  // Debris (bodies.ts: two-way coupled, landing on the set): every container a body (40 ft: 12.19 x 2.59 x
  // 2.44 m), mostly empty, so they float high and the flood carries them off the apron.
  const bodies: BodySpec[] = [];
  const debris: NonNullable<Dressing["debris"]> = [];
  let dh = 977;
  const drand = () => ((dh = (dh * 1103515245 + 12345) >>> 0) / 4294967296);
  const cHalf: [number, number, number] = [(12.19 * scale) / 2, (2.591 * scale) / 2, (2.438 * scale) / 2];
  for (const [z, high, wide, material] of stacks)
    for (let i = 0; i < wide; i++) {
      const tiers = high - (i % 3 === 2 ? 1 : 0);
      for (let j = 0; j < tiers; j++) {
        const pal = paints[material]!;
        const n = debris.length;
        const at: [number, number, number] = [quay + 0.3, ground + (2 * j + 1) * cHalf[1] + 0.0004 * (j + 0.5), z + i * 0.052 + 0.024];
        debris.push({ body: bodies.length, kind: "container", color: pal[(n * 7 + j * 3) % pal.length]!, seed: n });
        bodies.push({ ...boxBody(`container${n}`, cHalf, 220 + 260 * drand(), at, { round: 0.001 }), limits: DEBRIS_LIMITS, ...DEBRIS_FORCE });
      }
    }
  // Cars parked along the streets (4.5 x 1.5 x 1.8 m; air inside them, so they float a while).
  const carHalf: [number, number, number] = [(4.5 * scale) / 2, (1.5 * scale) / 2, (1.8 * scale) / 2];
  const carPaints: [number, number, number][] = [[0.5, 0.5, 0.5], [0.04, 0.04, 0.045], [0.6, 0.6, 0.58], [0.25, 0.03, 0.02], [0.05, 0.09, 0.2], [0.3, 0.3, 0.32], [0.45, 0.38, 0.25]];
  const cars: [number, number, number][] = [
    // (x, z, yaw degrees)
    [7.72, 1.94, 0], [8.0, 2.115, 0], [8.42, 1.94, 4], [8.85, 2.115, 0], [9.1, 1.94, -3], [9.5, 2.115, 0],
    [7.8, 0.99, 0], [8.25, 1.165, 2], [8.75, 0.99, 0],
    // (none on the waterfront road: the bore's run-up up the first facade threw the cars parked there tens of meters)
    [9.25, 0.99, 0], [9.05, 1.165, -2], [9.8, 2.115, 0],
  ];
  for (const [x, z, yaw] of cars) {
    const n = debris.length, a = (yaw * Math.PI) / 360;
    debris.push({ body: bodies.length, kind: "car", color: carPaints[n % carPaints.length]!, seed: n });
    bodies.push({ ...boxBody(`car${n}`, carHalf, 330 + 150 * drand(), [x, ground + carHalf[1] + 0.0004, z], { round: 0.003, rotation: [0, Math.sin(a), 0, Math.cos(a)] }), limits: DEBRIS_LIMITS, ...DEBRIS_FORCE });
  }
  // Boats in the harbour: three at the quay wall, one at a mooring (a box from keel to deck, floating at its draft).
  const bHalf: [number, number, number] = [(HARBOUR_BOAT.length * scale) / 2, (HARBOUR_BOAT.depth * scale) / 2, (HARBOUR_BOAT.beam * scale) / 2];
  const boatDensity = (1000 * HARBOUR_BOAT.draft) / HARBOUR_BOAT.depth;
  const boats: [number, number, number, [number, number, number]][] = [
    [quay - 0.06, 0.42, 90, [0.55, 0.08, 0.05]],
    [quay - 0.06, 0.78, -90, [0.05, 0.15, 0.3]],
    [quay - 0.06, 2.4, 90, [0.6, 0.6, 0.56]],
    [quay - 0.42, 2.65, 70, [0.08, 0.25, 0.15]],
  ];
  for (const [x, z, yaw, color] of boats) {
    const n = debris.length, a = (yaw * Math.PI) / 360;
    debris.push({ body: bodies.length, kind: "boat", color, seed: n });
    bodies.push({ ...boxBody(`boat${n}`, bHalf, boatDensity, [x, level - HARBOUR_BOAT.draft * scale + bHalf[1], z], { round: 0.006, rotation: [0, Math.sin(a), 0, Math.cos(a)] }), limits: DEBRIS_LIMITS, ...DEBRIS_FORCE });
  }
  dressing.debris = debris;
  const crane = { z: [1.6, 1.8], x: [quay + 0.06, quay + 0.32], top: ground + 0.56 };
  for (const x of crane.x)
    for (const z of crane.z) shapes.push({ kind: "box", min: [x - 0.009, ground, z - 0.009], max: [x + 0.009, crane.top, z + 0.009], material: "crane" , hidden: true });
  for (const z of crane.z) shapes.push({ kind: "box", min: [crane.x[0]! - 0.01, crane.top - 0.07, z - 0.01], max: [crane.x[1]! + 0.01, crane.top - 0.05, z + 0.01], material: "crane" , hidden: true });
  // (the boom, out over the water and back over the apron; the machinery house on it; the apex
  // posts the boom's stays would hang from)
  shapes.push({ kind: "box", min: [quay - 0.55, crane.top, crane.z[0]! - 0.014], max: [quay + 0.5, crane.top + 0.032, crane.z[1]! + 0.014], material: "crane" , hidden: true });
  shapes.push({ kind: "box", min: [quay + 0.22, crane.top + 0.032, crane.z[0]! + 0.02], max: [quay + 0.38, crane.top + 0.08, crane.z[1]! - 0.02], round: 0.004, material: "paint" , hidden: true });
  for (const z of crane.z) shapes.push({ kind: "box", min: [crane.x[1]! - 0.008, crane.top, z - 0.007], max: [crane.x[1]! + 0.008, crane.top + 0.2, z + 0.007], material: "crane" , hidden: true });
  dressing.cranes.push({
    at: [quay, ground, (crane.z[0]! + crane.z[1]!) / 2],
    legX: [(crane.x[0]! - quay) / scale, (crane.x[1]! - quay) / scale],
    legZ: (crane.z[1]! - crane.z[0]!) / 2 / scale,
    height: (crane.top - ground) / scale,
    boom: [-0.55 / scale, 0.5 / scale],
    color: [0.04, 0.12, 0.28],
  });
  // The town: two streets inland, rows of blocks between them.
  const streetsZ: [number, number][] = [
    [0.95, 1.2],
    [1.9, 2.15],
  ];
  const rows: [number, number][] = [
    [7.55, 8.3],
    [8.6, 9.35],
    [9.65, L + 4],
  ];
  const blocksZ: [number, number][] = [
    [-0.4, streetsZ[0]![0]],
    [streetsZ[0]![1], streetsZ[1]![0]],
    [streetsZ[1]![1], W + 0.4],
  ];
  // [height above ground, material] by row, then by block across.
  const heights: [number, MaterialKey][][] = [
    [[0.26, "plaster"], [0.3, "brick"], [0.24, "plaster"]],
    [[0.48, "brick"], [0.36, "concrete"], [0.55, "brick"]],
    [[0.62, "plaster"], [0.75, "brick"], [0.5, "plaster"]],
  ];
  rows.forEach(([x0, x1], r) =>
    blocksZ.forEach(([z0, z1], b) => {
      const [h, material] = heights[r]![b]!;
      // Dressed as buildings side by side along the street (their parapets' tops a little over the block's
      // height); only what the town's cameras see (the back row past x = 10.8 is left a plain box). Each
      // building's solids are the drawn building's (dressedBuildingSolids), run on out past the tank's sides.
      const zb: [number, number] = [Math.max(z0 + 0.04, -0.05), Math.min(z1 - 0.04, W + 0.05)];
      const end = Math.min(x1, 10.8);
      if (end < x1) shapes.push({ kind: "box", min: [end, 0, z0 + 0.04], max: [x1, ground + h, z1 - 0.04], round: 0.008, material, hidden: true });
      const n = Math.max(1, Math.round((end - x0) / 0.38));
      for (let k = 0; k < n; k++) {
        const seed = 17 + r * 31 + b * 7 + k * 3;
        const building = {
          footprint: [x0 + ((end - x0) * k) / n, zb[0], x0 + ((end - x0) * (k + 1)) / n, zb[1]] as [number, number, number, number],
          base: ground,
          top: ground + h + 0.01 + 0.03 * ((seed * 13) % 5) / 4,
          yaw: (b === 2 ? 90 : 0) as 0 | 90,
          seed,
          render: material === "plaster" || (seed * 7) % 3 === 0 ? 1 : 0,
        };
        dressing.buildings.push(building);
        shapes.push(...dressedBuildingSolids(building, scale, 1.5 / cellsPerMeter, material, [z0 + 0.04, z1 - 0.04]));
      }
    }),
  );
  // Trees on the hills: in clumps, where the wave never reaches (above 0.95, or out past the tank's sides).
  let hash = 12345;
  const rand = () => ((hash = (hash * 1103515245 + 12345) >>> 0) / 4294967296);
  for (let tries = 0; dressing.trees.length < 220 && tries < 20000; tries++) {
    const x = -1 + 13 * rand(), z = rand() < 0.5 ? -1.6 + 2.0 * rand() : W - 0.4 + 2.0 * rand();
    const y = terrainHeight(terrain, x, z);
    const outside = z < -0.03 || z > W + 0.03;
    if (!outside && y < 0.95) continue;
    if (x > quay - 0.2 && x < L + 4 && z > 0 && z < W) continue;
    // clumps: a coarse field of groves and clearings
    const grove = Math.sin(x * 2.3 + 1.1) * Math.sin(z * 3.1 + 0.4) + 0.5 * Math.sin(x * 5.7 - z * 4.3);
    if (grove < 0.15 && rand() > 0.15) continue;
    dressing.trees.push({ at: [x, y, z], height: 18 + 12 * rand() });
  }
  const scene: Scene = {
    name: "tsunami",
    domain: [L, H, W],
    cellsPerMeter,
    liquid: [{ min: [0, 0, 0], max: [quay, level, W] }, ...wave],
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
    // From the town's front, down the first street to the harbour and the wave.
    view: { target: [5.5, 0.55, 1.3], yaw: 1.45, pitch: 0.12, distance: 3.6 },
    look: "tsunami",
    dressing,
    bodies,
    bodiesHitSolids: true,
    bodyMaxStep: 0.006,
    // The bore forms in the film's 0.9 s preroll, one advance (renderFilm): with the speed limit's backstop taking
    // the runaway particles that once paced it, the CFL step there grew to ~10 ms (90 steps), and the flood broke
    // up into sheets and mist in the town. A film frame's step (simSpeed 0.2 at 30 fps) keeps it as it was tuned.
    maxStep: 1 / 150,
    // (the bore runs at ~1.5 m/s and its plunging jets under ~6: free fall from the domain's top is 5.8)
    speedLimit: 8,
    ...(options.whitewaterSlots ? { whitewaterSlots: options.whitewaterSlots } : {}),
    ...(options.bandHeadroom ? { bandHeadroom: options.bandHeadroom } : {}),
  };
  return options.crop ? cropTsunami(scene, options.crop) : scene;
}

/** TsunamiOptions.crop: the window [0, x1] x [0, y1] x [z0, z1] of the set, moved to start at z = 0. */
function cropTsunami(scene: Scene, crop: NonNullable<TsunamiOptions["crop"]>): Scene {
  const [L, H, W] = scene.domain;
  const x1 = crop.x1 ?? L, y1 = crop.y1 ?? H, z0 = crop.z0 ?? 0, z1 = crop.z1 ?? W;
  if (!(x1 > 0 && x1 <= L && y1 > 0 && y1 <= H && z0 >= 0 && z0 < z1 && z1 <= W)) throw new Error(`tsunami: crop ${JSON.stringify(crop)} is not inside the tank`);
  const v = (p: readonly [number, number, number]): [number, number, number] => [p[0], p[1], p[2] - z0];
  if (scene.sink) throw new Error("tsunami: a crop's drain would replace the scene's own");
  const top = y1 - 2 / scene.cellsPerMeter;
  const shapes: SolidShape[] = scene.solid!.shapes.map((sh) => {
    if (sh.kind === "box") return { ...sh, min: v(sh.min), max: v(sh.max) };
    if (sh.kind === "cylinder") return { ...sh, center: [sh.center[0], sh.center[1] - z0] };
    if (sh.kind === "sphere") return { ...sh, center: v(sh.center) };
    const t = sh.terrain;
    return {
      ...sh,
      terrain: {
        ...t,
        alongZ: t.alongZ?.map(([z, h]) => [z - z0, h] as [number, number]),
        mounds: t.mounds?.map((m) => ({ ...m, z: m.z - z0 })),
        ripple: t.ripple && { ...t.ripple, shift: [t.ripple.shift?.[0] ?? 0, (t.ripple.shift?.[1] ?? 0) - z0] },
        extent: { min: [t.extent.min[0], t.extent.min[1] - z0], max: [t.extent.max[0], t.extent.max[1] - z0] },
      },
    };
  });
  // The bodies wholly inside the window (their debris drawn as before, renumbered).
  const inside = (b: BodySpec) => {
    const r = b.rigid.radius;
    const [x, y, z] = b.position;
    return x - r > 0 && x + r < x1 && y + r < y1 && z - r > z0 && z + r < z1;
  };
  const kept = new Map<number, number>();
  const bodies = (scene.bodies ?? []).filter((b, i) => inside(b) && (kept.set(i, kept.size), true)).map((b) => ({ ...b, position: v(b.position) }));
  const d = scene.dressing!;
  const dressing: Dressing = {
    ...d,
    buildings: d.buildings?.map((b) => ({ ...b, footprint: [b.footprint[0], b.footprint[1] - z0, b.footprint[2], b.footprint[3] - z0] as [number, number, number, number] })),
    containers: d.containers?.map((c) => ({ ...c, at: [c.at[0], c.at[1] - z0] as [number, number] })),
    cranes: d.cranes?.map((c) => ({ ...c, at: v(c.at) })),
    trees: d.trees?.map((t) => ({ ...t, at: v(t.at) })),
    lighthouses: d.lighthouses?.map((l) => ({ ...l, at: v(l.at) })),
    debris: d.debris?.filter((e) => kept.has(e.body)).map((e) => ({ ...e, body: kept.get(e.body)! })),
  };
  return {
    ...scene,
    domain: [x1, y1, z1 - z0],
    // (the wave's boxes run the tank's width: clipped to the window, the plateau's velocity depends on x and y alone)
    liquid: scene.liquid.map((b) => ({ min: [b.min[0], b.min[1], Math.max(b.min[2] - z0, 0)], max: [Math.min(b.max[0], x1), Math.min(b.max[1], y1), Math.min(b.max[2] - z0, z1 - z0)] } as Box)).filter((b) => b.max[0] > b.min[0] && b.max[2] > b.min[2]),
    solid: { ...scene.solid!, shapes },
    open: { ...scene.open, x1: true },
    sink: { test: (p) => p[1] > top, wgsl: `fn sceneSink(p: vec3f) -> bool { return p.y > ${top}; }` },
    bodies,
    dressing,
    view: scene.view && { ...scene.view, target: v(scene.view.target) },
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
  storm: { label: "Storm sea", build: stormSea },
  stormShip: { label: "Storm sea with a ship", build: stormShip },
  floatBox: { label: "Floating box", build: floatingBox },
  floatShip: { label: "Floating ship", build: floatingShip },
  dropBox: { label: "Dropped box", build: droppedBox },
  // Offline films only (npm run film): the town is written into the raymarch shader, which takes minutes
  // to compile, and Chrome's watchdog kills the GPU process long before it is done.
  tsunami: { label: "Tsunami", build: tsunami, offline: true },
} as const;
export type SceneKey = keyof typeof SCENES;
/** Whether a scene can run live in a browser (see tsunami above). */
export const isLiveScene = (key: SceneKey): boolean => !("offline" in SCENES[key]);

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
