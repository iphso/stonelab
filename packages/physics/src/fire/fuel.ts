// Solid fuel: what it is made of, and how a piece of it lands on the ground.
//
// A fuel kind is a stick thickness, a pile height and a moisture content; the physics of a bed
// follows from those (see the ground kernel in solver.ts):
//   exposed surface per square metre of ground  = 4 load / (density x diameter)  (cylinders)
//   heated (thermally active) mass  ~ that surface x wood density x min(diameter / 2, 2 mm)
//   pyrolysis  ~ 0.012 kg/m^2s of hot wood surface
//   moisture  has to boil off (latent heat) before the fuel will burn
// So grass (2 mm blades) heats through in seconds and burns out in a few; kindling (2 cm
// sticks) catches easily and burns hot; logs (10 cm) take a long time to get going, burn for
// minutes and store enough heat to relight themselves.

export type FuelKindName = "grass" | "kindling" | "logs" | "twigs" | "foliage";

export interface FuelKind {
  /** Index stored per ground column (0 = bare earth). */
  index: number;
  label: string;
  /** Stick / blade diameter (m). */
  diameter: number;
  /** Typical pile height (m). */
  height: number;
  /** Moisture content, kg water per kg dry fuel: ~0.08 cured grass, 0.15 seasoned wood, 0.5 green. */
  moisture: number;
  /** Typical fuel load where it lies (kg/m^2). */
  load: number;
  /** Fraction of water landing on it that runs off. */
  runoff: number;
}

export const FUEL_KINDS: Record<FuelKindName, FuelKind> = {
  // Fine fuels by their surface-to-volume ratio sigma (Rothermel's fire-spread model):
  // "diameter" is the equivalent cylinder's, 4 / sigma. Cured grass: sigma ~11,500 1/m.
  grass: { index: 1, label: "Grass", diameter: 0.00035, height: 0.3, moisture: 0.08, load: 0.6, runoff: 0.1 },
  kindling: { index: 2, label: "Kindling", diameter: 0.02, height: 0.2, moisture: 0.1, load: 3, runoff: 0.3 },
  logs: { index: 3, label: "Logs", diameter: 0.1, height: 0.3, moisture: 0.15, load: 15, runoff: 0.5 },
  // a tree's fine wood and its leaves. Broadleaf foliage: sigma ~6,600 1/m (a 0.3 mm leaf, both
  // faces); live, it holds about its own dry mass in water (live fuel moisture ~100%)
  twigs: { index: 4, label: "Twigs", diameter: 0.006, height: 0.2, moisture: 0.12, load: 1, runoff: 0.2 },
  foliage: { index: 5, label: "Foliage", diameter: 0.0006, height: 0.3, moisture: 1.0, load: 0.5, runoff: 0.3 },
};

/** Kinds by their per-cell index. */
export const FUEL_KIND_LIST: FuelKind[] = Object.values(FUEL_KINDS).sort((a, b) => a.index - b.index);

/** Per-kind diameters by index, for the GPU, and a cell's fuel diameter: fuelX.w holds the
 * surface-weighted diameter of mixed fuel (d = M / sum(m_i / d_i), so that 4 M / (rho d) is the
 * mixture's surface per volume -- twigs and leaves in one crown cell); 0 means the kind's. */
export const FUEL_DIAMETER_WGSL = `const FUEL_DIAMETER = array<f32, ${FUEL_KIND_LIST.length + 1}>(0.0, ${FUEL_KIND_LIST.map((k) => k.diameter).join(", ")});
const FUEL_RUNOFF = array<f32, ${FUEL_KIND_LIST.length + 1}>(0.0, ${FUEL_KIND_LIST.map((k) => k.runoff).join(", ")});
fn fuelDiameter(fx: vec4f) -> f32 {
  if (fx.w > 0.0) { return fx.w; }
  return FUEL_DIAMETER[min(u32(fx.y + 0.5), ${FUEL_KIND_LIST.length}u)];
}`;

export const WOOD_DENSITY = 500; // kg/m^3
export const WOOD_CP = 1500; // J/(kg K)

/**
 * Fuel added to the volume: a stick (a log, a branch, kindling: a cylinder along an axis) or a
 * bed (a box or disc of bulk fuel on the ground: grass, litter, brush). Sticks are rasterised as
 * the wood they are; beds as their bulk density (load / height).
 */
export interface FuelDeposit {
  kind: FuelKindName;
  /** "map": a bed over the whole window, its load per column FireSolverOptions.groundFuel's times `load`. */
  shape: "stick" | "box" | "disc" | "map";
  /** Stick: the axis's midpoint. Box / disc: the bed's centre at ground level. Metres. */
  center: [number, number, number];
  /** Stick: axis direction in the ground plane (rad) and tilt up from it (rad). */
  angle?: number;
  tilt?: number;
  /** Stick: half its length and its radius (m). Disc: radius. */
  halfLength?: number;
  radius?: number;
  /** Box: half-extents in x and z (m). */
  halfExtents?: [number, number];
  /** Box / disc: bed height (m) and fuel load (kg/m^2 of ground); default the kind's. */
  height?: number;
  load?: number;
  /** Moisture content (kg water per kg fuel); default the kind's. */
  moisture?: number;
  /** 0..1 how uneven a bed's load is. */
  patchiness?: number;
  /** Start it burning at this temperature (K). */
  ignite?: number;
}

/** A visible piece of fuel (a log, a stick) for the renderer. */
export interface FuelPiece {
  kind: FuelKindName;
  /** Centre (m) of the stick's axis. */
  center: [number, number, number];
  /** Axis direction angle in the ground plane (rad) and tilt (rad, positive = up). */
  angle: number;
  tilt: number;
  length: number;
  radius: number;
  /** The fuel load its footprint started with (kg/m^2): it shrinks as the column's load drops. */
  refLoad: number;
}

/** A log of `length` m and `radius` m (its axis midpoint at height y) as a deposit and a piece. */
export function log(center: [number, number], angle: number, length = 0.8, radius = 0.06, y = radius, tilt = 0, kind: FuelKindName = "logs", moisture?: number): { deposit: FuelDeposit; piece: FuelPiece } {
  const area = length * 2 * radius;
  const load = (WOOD_DENSITY * Math.PI * radius * radius * length) / area;
  return {
    deposit: { kind, shape: "stick", center: [center[0], y, center[1]], angle, tilt, halfLength: length / 2, radius, moisture },
    piece: { kind, center: [center[0], y, center[1]], angle, tilt, length, radius, refLoad: load },
  };
}

/** A pile of logs: `count` logs criss-crossed in layers over a disc of `radius` m. */
export function logPile(center: [number, number], radius: number, count: number, rand: () => number, opts: { length?: number; logRadius?: number; moisture?: number } = {}): { deposits: FuelDeposit[]; pieces: FuelPiece[] } {
  const deposits: FuelDeposit[] = [], pieces: FuelPiece[] = [];
  const length = opts.length ?? radius * 1.8, lr = opts.logRadius ?? 0.06;
  for (let i = 0; i < count; i++) {
    const layer = Math.floor(i / 4);
    const a = (layer % 2) * (Math.PI / 2) + (rand() - 0.5) * 0.6 + (i % 4) * 0.12;
    const off = (rand() - 0.5) * radius * 0.8, perp = a + Math.PI / 2;
    const c: [number, number] = [center[0] + Math.cos(perp) * off, center[1] + Math.sin(perp) * off];
    const { deposit, piece } = log(c, a, length * (0.8 + 0.4 * rand()), lr * (0.8 + 0.4 * rand()), lr + layer * lr * 1.7, (rand() - 0.5) * 0.2, "logs", opts.moisture);
    deposits.push(deposit);
    pieces.push(piece);
  }
  return { deposits, pieces };
}

/** Kindling: many thin sticks scattered over a disc. */
export function kindling(center: [number, number], radius: number, count: number, rand: () => number): { deposits: FuelDeposit[]; pieces: FuelPiece[] } {
  const deposits: FuelDeposit[] = [], pieces: FuelPiece[] = [];
  for (let i = 0; i < count; i++) {
    const r = radius * Math.sqrt(rand()), t = rand() * Math.PI * 2;
    const c: [number, number] = [center[0] + r * Math.cos(t), center[1] + r * Math.sin(t)];
    const { deposit, piece } = log(c, rand() * Math.PI, 0.25 + 0.2 * rand(), 0.008 + 0.006 * rand(), 0.02 + rand() * 0.1, (rand() - 0.5) * 0.8, "kindling");
    deposits.push(deposit);
    pieces.push(piece);
  }
  return { deposits, pieces };
}

/** A seeded random number generator (mulberry32), so a scene builds the same pile every time. */
export function seeded(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
