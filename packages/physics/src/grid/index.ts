// Uniform MAC grids and what runs on them: WGSL index helpers, MacCormack advection, vorticity
// confinement, noise, sparse activity blocks.
export { Grid, gridWgsl, faceSamplerWgsl, cellSamplerWgsl, type Dims } from "./grid.js";
export { Advector, ADVECT_WORKGROUP, type AdvectorBuffers, type AdvectorOptions } from "./advect.js";
export { CURL_WGSL, CONFINEMENT_WGSL } from "./vorticity.js";
export { NOISE_WGSL } from "./noise.js";
export { ACTIVITY_BLOCK, activityDims, activityBlocks, activityWgsl } from "./activity.js";
