// The stack every solver shares: the Sim contract, the frame scheduler, the world's surface map,
// and the per-device pipeline store.
export type { Vec3, Domain, Field, Sim } from "./sim.js";
export { Scheduler, Scheduled, type ScheduleOptions } from "./scheduler.js";
export { SurfaceMap, SURFACE_TEXELS, SURFACE_CELL, SURFACE_WGSL, FRONT_GLOW_S } from "./surface.js";
export { computePipeline, renderPipeline, prewarm, sharedKitPipelines, pipelineStats } from "./pipelines.js";
