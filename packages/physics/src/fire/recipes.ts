// Fuel layouts -- what a scene, a host world or a tool puts on the ground -- and laying them into a
// solver. Positions are world metres; a layout is built on flat ground at y = 0 and raised onto a
// host's ground with `onGround`.
import type { Emitter, FireSolver, FuelBed } from "./solver.js";
import { kindling, logPile, seeded, type FuelDeposit, type FuelPiece } from "./fuel.js";
import { oakFuel, type TreeSpec } from "./tree.js";

export interface SceneFuel {
  beds?: FuelBed[];
  deposits?: FuelDeposit[];
  pieces?: FuelPiece[];
  /** A firelighter under the kindling: a small gas flame for `life` seconds. */
  starter?: { emitter: Emitter; life: number };
  /** Trees (a procedural oak): wood of every thickness and live leaves. */
  trees?: TreeSpec[];
}

/** A campfire: logs criss-crossed over a bed of kindling with a firelighter in it; by default
 * an established one (logs already hot and dry), else freshly laid (it has to catch). */
export function campfire(center: [number, number], radius: number, logs: number, seed = 1, moisture?: number, established = true): SceneFuel {
  const rand = seeded(seed);
  // an established fire: the logs have been burning a while -- hot through and dried out
  const pile = logPile(center, radius, logs, rand, { moisture: established ? 0.02 : moisture });
  if (established) for (const d of pile.deposits) d.ignite = 850;
  const sticks = kindling(center, radius * 0.7, Math.round(60 * radius / 0.3), rand);
  // the middle of the kindling already alight
  for (const d of sticks.deposits) if (Math.hypot(d.center[0] - center[0], d.center[2] - center[1]) < radius * 0.35) d.ignite = 800;
  // a firelighter in the middle, burning for fifteen seconds: the kindling has to catch from it
  const starter = { emitter: { position: [center[0], 0.08, center[1]] as [number, number, number], radius: Math.max(0.1, radius * 0.35), fuel: 5, temperature: 1300, flicker: 0.3 }, life: 15 };
  // an established fire sits on a bed of glowing coals: what keeps the logs going
  const coals: FuelBed[] = established ? [{ kind: "kindling", center, radius: radius * 0.9, load: 4, height: 0.08, patchiness: 0.4, ignite: { center, radius: radius * 0.9, temperature: 1050 } }] : [];
  return { beds: coals, deposits: [...sticks.deposits, ...pile.deposits], pieces: [...sticks.pieces, ...pile.pieces], starter };
}

/** A patch of dry grass (a disc), lit at one point on its edge (or not, without `light`). */
export function grassPatch(center: [number, number], radius: number, light?: [number, number], load?: number): SceneFuel {
  return { beds: [{ kind: "grass", center, radius, patchiness: 0.5, ...(load ? { load } : {}), ...(light ? { ignite: { center: light, radius: 0.4, temperature: 900 } } : {}) }] };
}

/** The same layout on ground at height `y` (a host world's terrain under the window). */
export function onGround(fuel: SceneFuel, y: number): SceneFuel {
  const up = <T extends { center: [number, number, number] }>(o: T): T => ({ ...o, center: [o.center[0], o.center[1] + y, o.center[2]] });
  return {
    ...fuel,
    ...(fuel.deposits ? { deposits: fuel.deposits.map(up) } : {}),
    ...(fuel.pieces ? { pieces: fuel.pieces.map(up) } : {}),
    ...(fuel.starter ? { starter: { ...fuel.starter, emitter: { ...fuel.starter.emitter, position: [fuel.starter.emitter.position[0], fuel.starter.emitter.position[1] + y, fuel.starter.emitter.position[2]] } } } : {}),
  };
}

/** Lays `fuel` into the solver as its scene (beds, deposits, trees, a starter) and resets it. */
export function layFuel(solver: FireSolver, fuel: SceneFuel): void {
  solver.beds = fuel.beds ?? [];
  solver.deposits = fuel.deposits ?? [];
  solver.scenePieces = fuel.pieces ?? [];
  solver.trees = fuel.trees ?? [];
  const trees = (fuel.trees ?? []).map((t) => oakFuel(solver.grid, t, solver.origin));
  solver.fields = trees.map((t) => t.field);
  for (const t of trees) solver.scenePieces = [...solver.scenePieces, ...t.pieces];
  const leaves = new Float32Array(trees.reduce((n, t) => n + t.leaves.length, 0));
  trees.reduce((o, t) => (leaves.set(t.leaves, o), o + t.leaves.length), 0);
  solver.sceneLeaves = leaves;
  solver.starter = fuel.starter ?? null;
  solver.reset();
}

/** Runs a layout's starter (a firelighter burning for its life) as the solver's emitter: call before
 * each step (FireWorld.beforeStep) for hosts without their own director. */
export function starterDirector(): (solver: FireSolver, dt: number) => void {
  let at: FireSolver["starter"] = null, left = 0;
  return (solver, dt) => {
    if (solver.starter !== at) { at = solver.starter; left = at?.life ?? 0; }
    left -= dt;
    solver.emitters.length = 0;
    if (at && left > 0) solver.emitters.push(at.emitter as Emitter);
  };
}
