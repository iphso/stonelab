// Heat: conservative 3D diffusion (StoneLab's Heat3D stencil) with fixed and driven cells,
// loaded from a .heatpack the Python package exports.
export { HeatSolver, type DrivingParams } from "./solver.js";
export { loadHeatpack, requireField, type Heatpack, type HeatpackManifest } from "./heatpack.js";
export { thermalWaveAnalytical, thermalWavePenetrationDepth, type ThermalWaveParams } from "./reference.js";
