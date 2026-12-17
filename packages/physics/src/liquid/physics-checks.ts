import type { Census } from "./census.js";
import type { SceneKey } from "./scene.js";
import type { SimulationOptions } from "./setup.js";

// The physics checks that keep optimizations honest: per scenario, a particle census
// (census.ts) taken after simulating to checkSeconds, against loose bounds. Run in Chrome by
// npm run bench (bench.ts), and in Node by npm run physics (scripts/physics-check.ts).

export interface Check {
  name: string;
  value: number;
  min?: number;
  max?: number;
  ok: boolean;
}

export interface Scenario {
  name: string;
  scene: SceneKey;
  options?: SimulationOptions;
  /** Simulated time before the timed step. */
  warmSeconds: number;
  /** Simulated time at which the physics checks are taken. */
  checkSeconds: number;
  /** Glugging: the height that separates drained water from the upper tank. */
  splitY?: number;
  checks: (c: Census) => Omit<Check, "ok">[];
}

const common = (c: Census): Omit<Check, "ok">[] => [
  { name: "non-finite particles", value: c.nonFinite, max: 0 },
  { name: "particles outside the tank", value: c.outside, max: 0 },
];

/** Bounds are "the solver still works", not tight regression targets: particle motion is
 * chaotic, so any change to the arithmetic grows into a visibly different flow. */
export const SCENARIOS: Scenario[] = [
  {
    name: "dambreak",
    scene: "dambreak",
    warmSeconds: 1,
    checkSeconds: 3,
    checks: (c) => [
      ...common(c),
      { name: "bulk particles per cell", value: c.bulkPpc, min: 7.5, max: 8.7 },
      // Mid-splash: some voids are real (entrained air); measured 0.019-0.027.
      { name: "porosity", value: c.porosity, max: 0.04 },
    ],
  },
  {
    // Above SPARSE_MIN_CELLS: the sparse pressure solve and extrapolation region.
    name: "dambreak48",
    scene: "dambreak",
    options: { res: 48 },
    warmSeconds: 1,
    checkSeconds: 3,
    checks: (c) => [
      ...common(c),
      { name: "bulk particles per cell", value: c.bulkPpc, min: 7.5, max: 8.7 },
      { name: "porosity", value: c.porosity, max: 0.04 },
    ],
  },
  {
    name: "glug",
    scene: "glug",
    warmSeconds: 2,
    checkSeconds: 3,
    splitY: 0.45,
    checks: (c) => [
      ...common(c),
      { name: "drained fraction", value: c.belowFraction, min: 0.02, max: 0.2 },
      { name: "particles in solids (fraction)", value: c.inSolid / c.particles, max: 1e-3 },
      { name: "bulk particles per cell", value: c.bulkPpc, min: 6.5, max: 9 },
      { name: "porosity", value: c.porosity },
    ],
  },
  {
    // Solids (cut-cell faces, collisions) and an open side the flood drains out of.
    name: "flood",
    scene: "flood",
    warmSeconds: 1,
    checkSeconds: 5,
    checks: (c) => [
      ...common(c),
      { name: "particles in solids (fraction)", value: c.inSolid / c.particles, max: 1e-3 },
      { name: "drained out of the open end (fraction)", value: c.goneFraction, min: 0.02 },
      { name: "bulk particles per cell", value: c.bulkPpc, min: 7, max: 9 },
    ],
  },
  {
    // Terrain (a heightfield under the cut-cell faces) and generated swells. Its slopes once
    // left a cell open with every face closed, and the pressure solve blew up in one step.
    name: "lagoon",
    scene: "lagoon",
    warmSeconds: 1,
    checkSeconds: 4,
    checks: (c) => [
      ...common(c),
      // Spray off the waves breaking on the reef reaches ~3.5 m/s; the blow-up, millions.
      { name: "max speed (m/s)", value: c.maxSpeed, max: 6 },
      { name: "particles in solids (fraction)", value: c.inSolid / c.particles, max: 1e-3 },
      { name: "bulk particles per cell", value: c.bulkPpc, min: 7, max: 9 },
    ],
  },
  {
    // Swells through relaxation zones on all four sides, out of one side and in at another.
    name: "ocean",
    scene: "ocean",
    warmSeconds: 1,
    checkSeconds: 6,
    checks: (c) => [
      ...common(c),
      { name: "max speed (m/s)", value: c.maxSpeed, max: 2 },
      { name: "bulk particles per cell", value: c.bulkPpc, min: 7, max: 9 },
    ],
  },
  {
    name: "pool",
    scene: "pool",
    warmSeconds: 0.5,
    checkSeconds: 2,
    checks: (c) => [
      ...common(c),
      { name: "max speed (m/s)", value: c.maxSpeed, max: 0.05 },
      { name: "bulk particles per cell", value: c.bulkPpc, min: 7.6, max: 8.4 },
      { name: "porosity", value: c.porosity, max: 0.005 },
    ],
  },
];


/** A census judged against a scenario's bounds. */
export function judge(scenario: Scenario, census: Census): Check[] {
  return scenario.checks(census).map((c) => ({ ...c, ok: (c.min === undefined || c.value >= c.min) && (c.max === undefined || c.value <= c.max) }));
}
