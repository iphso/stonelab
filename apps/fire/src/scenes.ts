// Presets: a scene is emitters + solver parameter overrides + look overrides. Bursts are
// one-shot emitters with a lifetime (the app ages them out).
import type { Emitter, FireParams } from "@stonelab/physics/fire/solver";
import { campfire, type SceneFuel } from "@stonelab/physics/fire/recipes";
import { box, builtInMesh, type Mesh, type SceneObject } from "@stonelab/physics/fire/objects";
import type { Look } from "@stonelab/render/fire/renderer";
import { MILL, blastPlan, blastMasonry, masonryDust, type Blast, type DustSource } from "@stonelab/render/geometry";
import type { SparkSettings } from "@stonelab/physics/fire/sparks";
import type { WaterSource } from "@stonelab/physics/fire/water";

/** One emitter of a scene burst, live for `life` s, starting `delay` s after the burst. */
export interface BurstLobe { emitter: Emitter; life: number; delay?: number }

/**
 * A ground-level detonation as lobes: a hot core, a ring of fuel lobes thrown up and out at staggered times
 * (so the fireball starts lumpy, not as one sphere), and a cool skirt of smoke pushed out along the ground (a
 * dust ring). Seeded, so the same scene gives the same burst.
 */
export function detonation(center: [number, number], size = 1, seed = 7): BurstLobe[] {
  let a = seed >>> 0;
  const rnd = () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const [cx, cz] = center;
  const lobes: BurstLobe[] = [
    { emitter: { position: [cx, 0.45 * size, cz], radius: 0.4 * size, fuel: 80, temperature: 1800, smoke: 1, velocity: [0, 4 * size, 0], flicker: 0.8 }, life: 0.22 },
  ];
  const n = 16;
  for (let i = 0; i < n; i++) {
    const ang = (i / n) * 2 * Math.PI + (rnd() - 0.5) * 0.6;
    const r = (0.3 + rnd() * 0.8) * size, y = (0.2 + rnd() * 1.1) * size;
    const out = 1 + rnd() * 3.5, up = 1.5 + rnd() * 4.5;
    lobes.push({
      emitter: { position: [cx + Math.cos(ang) * r, y, cz + Math.sin(ang) * r], radius: (0.18 + rnd() * 0.22) * size, fuel: 60 + rnd() * 40, temperature: 1600 + rnd() * 300, smoke: 1, velocity: [Math.cos(ang) * out * size, up * size, Math.sin(ang) * out * size], flicker: 0.9 },
      life: 0.1 + rnd() * 0.25, delay: rnd() * 0.3,
    });
  }
  const m = 14;
  for (let i = 0; i < m; i++) {
    const ang = (i / m) * 2 * Math.PI + (rnd() - 0.5) * 0.4;
    const r = (0.7 + rnd() * 0.5) * size, v = (6 + rnd() * 4) * size;
    lobes.push({
      emitter: { position: [cx + Math.cos(ang) * r, 0.18 * size, cz + Math.sin(ang) * r], radius: 0.28 * size, fuel: 0, temperature: 300, smoke: 8 + rnd() * 6, velocity: [Math.cos(ang) * v, 0.6 * size, Math.sin(ang) * v], flicker: 0.7 },
      life: 0.15 + rnd() * 0.12, delay: 0.02 + rnd() * 0.1,
    });
  }
  return lobes;
}

/** A room on an upper floor of a building, as colliders: the building's mass round it (below, above, the sides,
 * behind) and its front wall with window openings. The facade faces +z at `front`; the room spans x0..x1,
 * floor..ceil and back..front. Window openings: [x centre, width] along x, sill..head in y. */
export interface Room { x0: number; x1: number; floor: number; ceil: number; back: number; front: number; wall: number; sill: number; head: number; windows: [number, number][]; origin?: [number, number, number]; breaks?: number[]; holes?: [number, number, number, number][] }
function solid(name: string, lo: [number, number, number], hi: [number, number, number]): SceneObject {
  const e: [number, number, number] = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
  return { name, mesh: box(...e), position: [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2], rotation: [0, 0, 0], size: Math.max(...e), mode: "solid" };
}
function mergeBoxes(parts: [number, number, number, number, number, number][]): { mesh: Mesh; lo: number[]; hi: number[] } {
  const pos: number[] = [], idx: number[] = [];
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (const [ax, ay, az, bx, by, bz] of parts) {
    const m = box(bx - ax, by - ay, bz - az), base = pos.length / 3;
    for (let i = 0; i < m.positions.length; i += 3) {
      const p = [m.positions[i]! + (ax + bx) / 2, m.positions[i + 1]! + (ay + by) / 2, m.positions[i + 2]! + (az + bz) / 2];
      for (let a = 0; a < 3; a++) { lo[a] = Math.min(lo[a]!, p[a]!); hi[a] = Math.max(hi[a]!, p[a]!); }
      pos.push(...p);
    }
    for (const i of m.indices) idx.push(base + i);
  }
  return { mesh: { positions: new Float32Array(pos), indices: new Uint32Array(idx) }, lo, hi };
}
export function roomColliders(r: Room, [X, Y]: [number, number, number]): SceneObject[] {
  const f = r.front, b = r.front - r.wall;
  // the front wall: solid but for the windows (sill to head) and any holes the blast's masonry leaves
  // (x0, y0, x1, y1), open from the start as the windows are
  const open: [number, number, number, number][] = [...r.windows.map(([c, w]) => [c - w / 2, r.sill, c + w / 2, r.head] as [number, number, number, number]), ...(r.holes ?? [])];
  const xs = [...new Set([r.x0, r.x1, ...open.flatMap((o) => [o[0], o[2]])])].filter((x) => x >= r.x0 && x <= r.x1).sort((p, q) => p - q);
  const ys = [...new Set([r.floor, r.ceil, ...open.flatMap((o) => [o[1], o[3]])])].filter((y) => y >= r.floor && y <= r.ceil).sort((p, q) => p - q);
  const wall: [number, number, number, number, number, number][] = [];
  for (let i = 0; i + 1 < xs.length; i++) {
    const cx = (xs[i]! + xs[i + 1]!) / 2;
    // (a column of cells: merged up while solid)
    let y0: number | null = null;
    for (let j = 0; j + 1 < ys.length; j++) {
      const cy = (ys[j]! + ys[j + 1]!) / 2;
      const solidCell = !open.some((o) => cx > o[0] && cx < o[2] && cy > o[1] && cy < o[3]);
      if (solidCell && y0 === null) y0 = ys[j]!;
      if (!solidCell && y0 !== null) { wall.push([xs[i]!, y0, b, xs[i + 1]!, ys[j]!, f]); y0 = null; }
    }
    if (y0 !== null) wall.push([xs[i]!, y0, b, xs[i + 1]!, ys[ys.length - 1]!, f]);
  }
  const fw = mergeBoxes(wall);
  return [
    solid("Below", [0, 0, 0], [X, r.floor, f]),
    solid("Above", [0, r.ceil, 0], [X, Y, f]),
    solid("Left", [0, r.floor, 0], [r.x0, r.ceil, f]),
    solid("Right", [r.x1, r.floor, 0], [X, r.ceil, f]),
    solid("Back", [r.x0, r.floor, 0], [r.x1, r.ceil, r.back]),
    { name: "Front wall", mesh: fw.mesh, position: [(fw.lo[0]! + fw.hi[0]!) / 2, (fw.lo[1]! + fw.hi[1]!) / 2, (fw.lo[2]! + fw.hi[2]!) / 2], rotation: [0, 0, 0], size: Math.max(fw.hi[0]! - fw.lo[0]!, fw.hi[1]! - fw.lo[1]!, fw.hi[2]! - fw.lo[2]!), mode: "solid" },
  ];
}
/** The room's gas explosion: the room filled with an unlit fuel-air mix, then lit at the back, with the flame
 * front swept through the room toward the windows in `sweep` s (the grid can't carry a turbulent deflagration
 * front, tens of m/s, on its own: it would creep at the cells' diffusion speed). Seeded. */
export function roomBlast(r: Room, fill = 8, fillTime = 0.25, light = 0.3, sweep = 0.14, seed = 11, jet = 18, vent: "lobes" | "slot" | "none" = "lobes", gust = 0, smokeCold = 1, smokeHot = 1): BurstLobe[] {
  let a = seed >>> 0;
  const rnd = () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const z1 = r.front - r.wall;
  const c: [number, number, number] = [(r.x0 + r.x1) / 2, (r.floor + r.ceil) / 2, (r.back + z1) / 2];
  const h: [number, number, number] = [(r.x1 - r.x0) / 2 - 0.1, (r.ceil - r.floor) / 2 - 0.1, (z1 - r.back) / 2 - 0.1];
  const lobes: BurstLobe[] = [{ emitter: { position: c, radius: 0, halfExtents: h, shape: "box", fuel: fill, temperature: 300 }, life: fillTime }];
  // the front: igniters from a point at the back-left, spreading out across the room
  const o: [number, number, number] = r.origin ?? [c[0] - h[0] * 0.4, r.floor + 0.7, r.back + 0.5];
  const n = 26;
  for (let i = 0; i < n; i++) {
    const p: [number, number, number] = [r.x0 + 0.3 + rnd() * (r.x1 - r.x0 - 0.6), r.floor + 0.3 + rnd() * (r.ceil - r.floor - 0.6), r.back + 0.3 + rnd() * (z1 - r.back - 0.6)];
    const d = Math.hypot(p[0] - o[0], p[1] - o[1], p[2] - o[2]) / Math.hypot(h[0] * 2, h[1] * 2, h[2] * 2);
    lobes.push({ emitter: { position: p, radius: 0.35 + rnd() * 0.2, fuel: 0, temperature: 1800 }, life: 0.05, delay: light + d * sweep });
  }
  lobes.push({ emitter: { position: o, radius: 0.4, fuel: 0, temperature: 1800 }, life: 0.06, delay: light });
  // the vent: what the windows let go when they fail -- unburnt mix driven out ahead of the flame, lit as it
  // leaves (a vented gas explosion's external fireball). The sim's own expansion is too gentle at this grid.
  // "lobes" (balls outside each window) reads as round, distinct fronts; "slot" drives it through the opening.
  for (const [wi, [wx, ww]] of r.windows.entries()) {
    const d = Math.hypot(wx - o[0], (r.sill + r.head) / 2 - o[1], z1 - o[2]) / Math.hypot(h[0] * 2, h[1] * 2, h[2] * 2);
    const t = r.breaks?.[wi] ?? light + d * sweep * 0.8;
    const wy = (r.sill + r.head) / 2;
    if (vent === "none") continue;
    if (vent === "slot") {
      // the vent as the opening itself: the room's pressure drains through the window as a jet the shape of the
      // hole, its speed falling as the room empties. The first slugs are the unburnt mix pushed ahead of the
      // flame (cold); the flame follows them out and lights the cloud from behind. Short, overlapping pulses
      // with noise in the mask, so the jet's shear layers roll up instead of leaving as one smooth slug.
      // No two windows vent alike: how hard each one blows, and how long after its glass goes the flame
      // follows the unburnt mix out, depend on where it is and what was in the way.
      const half: [number, number, number] = [ww / 2 - 0.04, (r.head - r.sill) / 2 - 0.04, r.wall / 2 + 0.1];
      const strength = 0.6 + rnd() * 0.7, lag = rnd() * 0.04;
      const n = 9;
      for (let k = 0; k < n; k++) {
        const hot = k >= 2;
        const tk = (k / n) * 0.22 + rnd() * 0.015 + (hot ? lag : 0);
        const v = jet * strength * Math.exp(-tk / 0.12) * (0.75 + rnd() * 0.5);
        lobes.push({
          emitter: { position: [wx, wy, r.front - r.wall / 2 + 0.05], radius: 0, halfExtents: half, shape: "box", fuel: hot ? 50 + rnd() * 30 : 110 + rnd() * 30, temperature: hot ? 1400 + rnd() * 300 : 300, smoke: hot ? smokeHot : smokeCold, velocity: [(rnd() - 0.5) * v * 0.25, v * (0.05 + rnd() * 0.12), v], flicker: 1, gust },
          life: 0.035 + rnd() * 0.02, delay: t + tk,
        });
      }
      continue;
    }
    for (let k = 0; k < 3; k++) {
      const v = jet * (0.7 + rnd() * 0.6);
      lobes.push({
        emitter: { position: [wx + (rnd() - 0.5) * ww * 0.4, wy + (rnd() - 0.5) * 0.5, r.front + 0.2 + k * 0.25], radius: Math.min(ww, r.head - r.sill) * (0.32 + rnd() * 0.12), fuel: 70 + rnd() * 30, temperature: 1500 + rnd() * 300, smoke: 1, velocity: [(rnd() - 0.5) * v * 0.3, v * (0.08 + rnd() * 0.15), v], flicker: 0.9, gust },
        life: 0.1 + rnd() * 0.12, delay: t + k * 0.03 + rnd() * 0.03,
      });
    }
  }
  return lobes;
}
/** The window-blowout hero: the mill's second storey, three bays, in a 14 x 18 x 14 m box with the facade at
 * z = 7. The path tracer places the building at MILL_AT (box = world) with the same MILL_BLAST. */
export const MILL_BLAST: Blast = { storey: 1, bays: [3, 4, 5], light: 0.3, sweep: 0.1, masonry: { aprons: [3, 4, 5], piers: [4], speed: 6, chunk: 12, seed: 1 } };
export const MILL_DOMAIN: [number, number, number] = [26, 22, 14];
const millPlan = blastPlan(MILL, MILL_BLAST);
export const MILL_AT: [number, number] = [MILL_DOMAIN[0] / 2 - (millPlan.room.x0 + millPlan.room.x1) / 2, 7];
export const MILL_ROOM: Room = {
  ...millPlan.room, x0: millPlan.room.x0 + MILL_AT[0], x1: millPlan.room.x1 + MILL_AT[0], back: millPlan.room.back + MILL_AT[1], front: MILL_AT[1],
  windows: millPlan.windows.map((w) => [w.centre + MILL_AT[0], w.width] as [number, number]),
  origin: [millPlan.origin[0] + MILL_AT[0], millPlan.origin[1], millPlan.origin[2] + MILL_AT[1]],
  breaks: millPlan.windows.map((w) => w.breaks),
  // the masonry the blast takes, as holes in the room's front wall (its frames, clipped to the room)
  holes: (blastMasonry(MILL, MILL_BLAST)?.panels ?? []).map((p) => [p.frame.u0 + MILL_AT[0], Math.max(p.frame.v0, millPlan.room.floor), p.frame.u1 + MILL_AT[0], Math.min(p.frame.v1, millPlan.room.ceil)] as [number, number, number, number]).filter((h) => h[3] > h[1]),
};
/** A dust source (building frame) as an emitter in the mill box: dust only, no heat, no fuel. */
export function dustEmitter(d: DustSource, at: [number, number] = MILL_AT): Emitter {
  const c: [number, number, number] = [(d.lo[0] + d.hi[0]) / 2 + at[0], (d.lo[1] + d.hi[1]) / 2, (d.lo[2] + d.hi[2]) / 2 + at[1]];
  const h: [number, number, number] = [(d.hi[0] - d.lo[0]) / 2, (d.hi[1] - d.lo[1]) / 2, (d.hi[2] - d.lo[2]) / 2];
  if (d.round) return { position: c, radius: Math.max(h[0], h[1], h[2]), shape: "sphere", fuel: 0, temperature: 0, dust: d.dust, velocity: d.velocity, flicker: 0.6, gust: 0.4 };
  return { position: c, radius: 0, halfExtents: h, shape: "box", fuel: 0, temperature: 0, dust: d.dust, velocity: d.velocity, flicker: 0.6, gust: 0.4 };
}
/** The mill blast's own masonry dust (cracks as panels go, the dropped wall, sifting edges), as timed lobes. */
const millDust = (): BurstLobe[] => masonryDust(blastMasonry(MILL, MILL_BLAST)!).map((d) => ({ emitter: dustEmitter(d), life: d.life, delay: d.at }));
export const HERO_ROOM: Room = { x0: 1.5, x1: 10.5, floor: 3.6, ceil: 6.6, back: 1.0, front: 5.0, wall: 0.45, sill: 4.5, head: 6.2, windows: [[3.3, 1.4], [6, 1.4], [8.7, 1.4]] };

export interface Scene {
  label: string;
  description: string;
  /** The box (m), default 2 x 3 x 2. Bigger boxes get coarser cells for the same cell budget. */
  domain?: [number, number, number];
  /** Gas emitters (burners, jets, a pool of fuel), positioned in metres within the box. */
  emitters: (size: [number, number, number]) => Emitter[];
  /** Solid fuel on the ground: beds spread over an area (grass, brush) and pieces (logs,
   * kindling). It burns from its own heat, spreads, and has to be cooled through to go out. */
  fuel?: (size: [number, number, number]) => SceneFuel;
  params?: Partial<FireParams>;
  look?: Partial<Look>;
  /** Overrides of the ember defaults (a campfire's lazy trickle and occasional pop). */
  sparks?: Partial<SparkSettings>;
  /** Water the scene starts with (rain, a sprinkler). */
  water?: (size: [number, number, number]) => WaterSource[];
  /** Start with the draggable ball in the plume. */
  obstacle?: boolean;
  /** Meshes in the fire (objects.ts): colliders, burning surfaces, wood. */
  objects?: (size: [number, number, number]) => SceneObject[];
  /** Timed one-shot emitters (fireballs): every `every` seconds from `first`. */
  /** Timed bursts. `make` may return several lobes; a lobe with `delay` (s) starts that much later. */
  bursts?: { every: number; first?: number; make: (size: [number, number, number]) => BurstLobe | BurstLobe[] };
}

export const SCENES = {
  campfire: {
    label: "Campfire",
    description: "A pile of logs burning on its own heat: embers glowing under licking flames, a smoke column. It takes real water to put out.",
    emitters: () => [],
    fuel: ([x, , z]) => campfire([x / 2, z / 2], 0.32, 6),
  },
  torch: {
    label: "Torch",
    description: "A small, hot jet you can drag around -- leave trails of fire through the air.",
    emitters: ([x, y, z]) => [{ position: [x / 2, y * 0.3, z / 2], radius: 0.13, fuel: 9, temperature: 1600, velocity: [0, 1.2, 0], flicker: 0.3 }],
    params: { vorticity: 5, turbulence: 4 },
    sparks: { rate: 0, pops: 0 },
  },
  burner: {
    label: "Gas burner",
    description: "A clean, fast jet: little soot, a strong blue reaction zone, sharp flame.",
    emitters: ([x, , z]) => [{ position: [x / 2, 0.1, z / 2], radius: 0.16, fuel: 7, temperature: 1500, velocity: [0, 3.5, 0], flicker: 0.1 }],
    params: { sootYield: 0.12, turbulence: 6, vorticity: 4 },
    look: { blueCore: 2.5, flameBase: 3.5, sootEmission: 0.5 },
    sparks: { rate: 0, pops: 0 },
  },
  wall: {
    label: "Wall of fire",
    description: "A long trench of brush burning end to end: a curtain of flame breaking into tongues.",
    emitters: () => [],
    fuel: ([x, , z]) => ({ beds: [{ kind: "kindling", center: [x / 2, z / 2], halfExtents: [x * 0.38, 0.1], load: 4, height: 0.25, patchiness: 0.4, ignite: { center: [x * 0.2, z / 2], radius: 0.25, temperature: 1000 } }] }),
  },
  inferno: {
    label: "Inferno",
    description: "A big, sooty pool fire: heavy black smoke rolling out of the top of the flames.",
    emitters: ([x, , z]) => [{ position: [x / 2, 0.1, z / 2], radius: 0.1, halfExtents: [x * 0.16, 0.08, z * 0.16], shape: "box", fuel: 5, temperature: 1300, flicker: 0.7 }],
    params: { sootYield: 1.6, smokeDecay: 0.03, vorticity: 7, turbulence: 7 },
    look: { smokeDensity: 3.5, smokeAlbedo: 0.15 },
    sparks: { rate: 0.3, pops: 1.0, popSize: 12 },
  },
  obstacle: {
    label: "Around a ball",
    description: "A campfire with a solid ball in the plume -- drag the ball and watch the flame wrap around it.",
    emitters: () => [],
    fuel: ([x, , z]) => campfire([x / 2, z / 2], 0.3, 6, 2),
    obstacle: true,
  },
  windy: {
    label: "Windblown",
    description: "Campfire in a crosswind: the plume leans and shreds downwind.",
    emitters: () => [],
    fuel: ([x, , z]) => campfire([x * 0.3, z / 2], 0.3, 6, 3),
    params: { wind: [1.6, 0, 0], windStrength: 0.8 },
  },
  day: {
    label: "Daylight",
    description: "The campfire in sunlight: flames pale against the sky, smoke lit and shadowed by the sun.",
    emitters: () => [],
    fuel: ([x, , z]) => campfire([x / 2, z / 2], 0.32, 6, 4),
    look: { sky: "day", sunIntensity: 1.6, intensity: 2.2 },
  },
  fireball: {
    label: "Fireball",
    description: "Fuel released in a burst, every few seconds: it ignites, swells and rolls up into a mushroom of flame and soot.",
    emitters: () => [],
    bursts: {
      every: 4.5,
      first: 0.2,
      make: ([x, , z]) => ({ emitter: { position: [x / 2, 0.4, z / 2], radius: 0.34, fuel: 70, temperature: 1700, smoke: 1, velocity: [0, 1.2, 0], flicker: 0.3 }, life: 0.3 }),
    },
    params: { sootYield: 1.4, vorticity: 12, turbulence: 16, turbulenceScale: 4, smokeDecay: 0.06 },
    look: { smokeAlbedo: 0.3 },
    // debris thrown out by the burst: hotter, more of them, flung hard
    sparks: { rate: 4, pops: 0, temperature: 1450, brightness: 8, cooling: 1.6, drag: 0.25, weight: 0.15, streak: 0.8 },
  },
  fireballHero: {
    label: "Fireball (hero)",
    description: "One large burst of fuel in a tall box: it ignites, swells and rolls up into a dark mushroom of soot. Built for path-traced films.",
    domain: [8, 14, 8],
    emitters: () => [],
    bursts: {
      every: 1e9,
      first: 0.1,
      make: ([x, , z]) => ({ emitter: { position: [x / 2, 0.7, z / 2], radius: 1.0, fuel: 70, temperature: 1700, smoke: 1, velocity: [0, 1.5, 0], flicker: 0.3 }, life: 0.45 }),
    },
    params: { sootYield: 1.4, vorticity: 12, turbulence: 16, turbulenceScale: 4, smokeDecay: 0.03 },
    look: { smokeAlbedo: 0.3 },
    sparks: { rate: 0, pops: 0 },
  },
  detonationHero: {
    label: "Detonation (hero)",
    description: "A ground-level detonation: lobes of fuel thrown up and out at staggered times, and a dust ring pushed out along the ground, rolling up into a soot column. Built for path-traced films.",
    domain: [10, 14, 10],
    emitters: () => [],
    bursts: { every: 1e9, first: 0.05, make: ([x, , z]) => detonation([x / 2, z / 2], 1.1) },
    params: { sootYield: 1.4, vorticity: 14, turbulence: 18, turbulenceScale: 3, smokeDecay: 0.02 },
    look: { smokeAlbedo: 0.3 },
    sparks: { rate: 0, pops: 0 },
  },
  rain: {
    label: "Rain",
    description: "A campfire in a downpour: drops hiss into steam in the flame, the bed soaks and cools, and the fire struggles.",
    emitters: () => [],
    fuel: ([x, , z]) => campfire([x / 2, z / 2], 0.32, 6, 5),
    water: ([x, y, z]) => [{ kind: "rain", position: [x / 2, y * 0.98, z / 2], velocity: [0, 0, 0], spread: x * 0.5, flow: 0.25, dropRadius: 1.2e-3 }],
    look: { sky: "night" },
  },
  firefight: {
    label: "Hose",
    description: "A burning log pile and a fire hose: aim with the Hose tool, cool the bed through, and watch it fight back where you stop.",
    emitters: () => [],
    fuel: ([x, , z]) => campfire([x / 2, z / 2], 0.45, 14, 7),
    sparks: { rate: 0.3, pops: 0.8, popSize: 10 },
  },
  bonfire: {
    label: "Bonfire",
    description: "A big log pile, metres of roaring flame and tens of megajoules in the bed. Try putting this one out.",
    domain: [4, 6, 4],
    emitters: () => [],
    fuel: ([x, , z]) => campfire([x / 2, z / 2], 0.75, 28, 11),
    sparks: { rate: 0.4, pops: 1.5, popSize: 16, temperature: 1350 },
  },
  build: {
    label: "Build",
    description: "Bare ground, a patch of grass and an unlit pile of kindling under a few logs. Add fuel, light it with Ignite, feed it, put it out.",
    emitters: () => [],
    fuel: ([x, , z]) => {
      const laid = campfire([x * 0.4, z / 2], 0.28, 5, 21, undefined, false);
      laid.starter = undefined;
      for (const d of laid.deposits ?? []) d.ignite = undefined;
      return { ...laid, beds: [{ kind: "grass", center: [x * 0.75, z * 0.5], radius: 0.45, patchiness: 0.4 }] };
    },
  },
  grassfire: {
    label: "Grass fire",
    description: "A field of dry grass lit at one edge, in a breeze: the front runs downwind, leaving ash and smouldering patches behind.",
    domain: [8, 3, 8],
    emitters: () => [],
    fuel: ([x, , z]) => ({ beds: [{ kind: "grass", center: [x / 2, z / 2], halfExtents: [x * 0.46, z * 0.46], patchiness: 0.5, ignite: { center: [x * 0.15, z / 2], radius: 0.5, temperature: 900 } }] }),
    params: { charHeat: 4e5, wind: [2, 0, 0.3], windStrength: 0.5 },
    look: { blueCore: 0.1 },
    sparks: { rate: 0.2, pops: 0.6, popSize: 8 },
  },
  oak: {
    label: "Oak in a dry field",
    description: "A procedural oak (a 7 m specimen) in late-summer drought, a grass fire coming at it on the wind. Its leaves and wood are alive and wet: whether it torches depends on how long the flames under it last.",
    domain: [10, 7, 10],
    emitters: () => [],
    fuel: ([x, , z]) => ({
      beds: [{ kind: "grass", center: [x / 2, z / 2], halfExtents: [x * 0.47, z * 0.47], patchiness: 0.4, load: 0.8, height: 0.4, ignite: { center: [x * 0.1, z / 2], radius: 0.6, temperature: 900 } }],
      trees: [{ seed: 7, scale: 0.3, base: [x * 0.52, z * 0.5], foliageMoisture: 0.75, woodMoisture: 0.45 }],
    }),
    params: { charHeat: 4e5, wind: [1.5, 0, 0.2], windStrength: 0.5 },
    look: { blueCore: 0.1, sky: "day", sunIntensity: 1.6, intensity: 2.2 },
    sparks: { rate: 0.25, pops: 0.6, popSize: 8 },
  },
  wildfire: {
    label: "Wildfire",
    description: "A 60 x 60 m field of dry grass in a steady wind, lit at one corner. The simulation box is a window onto it that follows the fire -- grows with the front, moves with it, and pages burnt ground out and back in.",
    // (16 cm cells: the window's budget then covers ~30 m of front -- a 60 m fire is a
    // landscape-scale view, and a front bigger than the window gets cut off at its edge)
    domain: [16, 8, 16],
    emitters: () => [],
    fuel: () => ({ beds: [{ kind: "grass", center: [25, 25], halfExtents: [30, 30], patchiness: 0.5, load: 0.6, ignite: { center: [3, 5], radius: 0.8, temperature: 900 } }] }),
    params: { charHeat: 4e5, wind: [2.5, 0, 1.0], windStrength: 0.5 },
    look: { blueCore: 0.1 },
    sparks: { rate: 0.2, pops: 0.6, popSize: 8 },
  },
  statue: {
    label: "Statue in the plume",
    description: "A torus knot hung over a gas fire: the flame splits around it, licks through the loops and wraps the smoke behind. Drag it with the Object tool -- it pushes the gas as it moves.",
    domain: [3, 4, 3],
    emitters: ([x, , z]) => [{ position: [x / 2, 0.15, z / 2], radius: 0.3, fuel: 8, temperature: 1500, velocity: [0, 2.5, 0], flicker: 0.3, smoke: 0.4 }],
    objects: ([x, , z]) => [{ name: "Torus knot", mesh: builtInMesh("Torus knot"), position: [x / 2, 1.5, z / 2], rotation: [0.4, 0, 0.2], size: 1.2, mode: "solid" }],
    params: { sootYield: 0.5 },
  },
  burningball: {
    label: "Burning sphere",
    description: "A sphere whose whole surface is on fire (a mesh emitter): flames stream up its sides and meet above it.",
    domain: [3, 4, 3],
    emitters: () => [],
    objects: ([x, , z]) => [{ name: "Sphere", mesh: builtInMesh("Sphere"), position: [x / 2, 0.9, z / 2], rotation: [0, 0, 0], size: 0.8, mode: "burning", burn: { fuel: 7, temperature: 1350, thickness: 0.06, smoke: 0.4 } }],
  },
  crate: {
    label: "Wooden crate",
    description: "A solid wooden crate on a bed of burning kindling: it chars from the bottom and the edges in, its corners round off and it burns away.",
    domain: [2.4, 3, 2.4],
    emitters: () => [],
    fuel: ([x, , z]) => ({ beds: [{ kind: "kindling", center: [x / 2, z / 2], radius: 0.45, load: 4, height: 0.1, ignite: { center: [x / 2, z / 2], radius: 0.4, temperature: 1000 } }] }),
    objects: ([x, , z]) => [{ name: "Crate", mesh: builtInMesh("Crate"), position: [x / 2, 0.1 + 0.25, z / 2], rotation: [0, 0.4, 0], size: 0.6, mode: "wood", moisture: 0.1 }],
  },
  roomBlast: {
    label: "Room blast",
    description: "A gas explosion in an upper-floor room: the fuel-air mix lights at the back, the blast blows out through the windows and rolls up the facade.",
    domain: MILL_DOMAIN,
    emitters: () => [],
    objects: (size) => roomColliders(MILL_ROOM, size),
    // (the burst starts at t = first: the plan's times are from the sim's start, so first = 0 lines them up)
    bursts: { every: 1e9, first: 0, make: () => [...roomBlast(MILL_ROOM, 8, 0.25, MILL_BLAST.light, MILL_BLAST.sweep, 11, 30, "slot", 0.65, 24, 6), ...millDust()] },
    // (soot as dark to its own heat as the renderer draws it -- smokeDensity 18 at albedo 0.2 -- and seen
    // through the cloud round it, so the fireball's inside keeps its heat and its skin cools; no hotter than
    // a hydrocarbon flame burns)
    // (the fourth channel is brick dust here, not steam: heavier than air -- a dust-laden cloud slumps and
    // runs along the ground -- and drawn as dust)
    params: { sootYield: 0.8, vorticity: 14, turbulence: 10, turbulenceScale: 3, smokeDecay: 0.02, fuelDecay: 0, sootAbsorption: 6, radiationReach: 0.8, maxTemperature: 2300, steamBuoyancy: -0.8 },
    look: { smokeAlbedo: 0.3, vapour: "dust", mist: 120 },
    sparks: { rate: 0, pops: 0 },
  },
} satisfies Record<string, Scene>;

export type SceneKey = keyof typeof SCENES;
export const isSceneKey = (k: string): k is SceneKey => k in SCENES;

/** A burst: a ball of fuel that ignites and pushes outward -- an explosion's fireball. */
export function burst(position: [number, number, number], radius: number): Emitter {
  return { position, radius, fuel: 60, temperature: 1700, smoke: 2, flicker: 0.4 };
}
