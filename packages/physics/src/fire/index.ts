// Fire: low-Mach combustion on an open MAC grid, solid fuel (beds, sticks, trees, meshes), water
// spray and sparks riding the gas, and a window that follows the fire through an unbounded world.
export { FireWorld, gridFor, groundBelow, type Attachment, type FireWorldOptions } from "./world.js";
export { FireSim, type FireSimOptions } from "./sim.js";
export { FireSolver, DEFAULT_PARAMS, STEP_SLICES, MAX_EMITTERS, type FireParams, type FireSolverOptions, type Emitter, type EmitterShape, type FuelBed, type Obstacle } from "./solver.js";
export { FUEL_KINDS, FUEL_KIND_LIST, log, logPile, kindling, type FuelKind, type FuelKindName, type FuelDeposit, type FuelPiece } from "./fuel.js";
export { oakFuel, oakSkeleton, type TreeSpec, type TreeFuel } from "./tree.js";
export { Sparks, DEFAULT_SPARKS, type SparkSettings } from "./sparks.js";
export { WaterSpray, DEFAULT_WATER, type WaterSource, type WaterSourceKind, type WaterSettings } from "./water.js";
export { GroundFront, type FrontOptions, type FrontRect } from "./front.js";
export { WindowManager, migrate, DEFAULT_WINDOW, type WindowPlan, type WindowOptions, type FuelPages } from "./window.js";
export { BUILT_IN_MESHES, builtInMesh, parseMeshFile, OBJECT_MODES, type Mesh, type ObjectMode, type SceneObject } from "./objects.js";
export { campfire, grassPatch, onGround, layFuel, starterDirector, type SceneFuel } from "./recipes.js";
