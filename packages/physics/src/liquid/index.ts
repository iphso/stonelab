// Liquid: ST-FLIP (Spatiotemporal FLIP, Braun et al. 2026) on a MAC grid -- free surface, white
// water, an analytic open sea with a roaming tank, wakes carried across it.
export { FlipSolver, DEFAULT_SETTINGS, type SolverSettings, type SolverSnapshot, type SavedSolverState } from "./solver.js";
export { LiquidSim } from "./sim.js";
export { SCENES, gridLayout, chooseStep, type Scene, type SceneKey, type GridLayout, type Box } from "./scene.js";
export { createSimulation, buildSimulation, type SimulationOptions } from "./setup.js";
export { solidField, terrainHeight, type SolidSpec, type SolidShape, type Terrain } from "./solids.js";
export { oceanOf, OceanSurface } from "./ocean.js";
export type { Ocean } from "./ocean.js";
export { Wakes, type WakeOptions, type Boat } from "./wakes.js";
export { Whitewater } from "./whitewater.js";
export { TankMover } from "./relocate.js";
export type { TankMoverOptions } from "./relocate.js";
