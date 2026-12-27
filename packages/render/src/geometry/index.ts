// @stonelab/render/geometry: procedural geometry shared across StoneLab and Loom. Plain typed-array
// meshes (no three.js), a builder with a transform stack, primitives and profiles, noise (CPU and a
// bit-matched WGSL twin), dual contouring for distance-field parts, a SAH BVH with a cavity bake, and
// procedural assets built from them (the ISO shipping container). Lifted from Loom: noise + WGSL twin
// (rocks), dual contouring (rocks), Rng and Perlin/Worley (tree), ground-plane splines (structures),
// ray queries (physics).
export * from "./mesh.js";
export * from "./primitives.js";
export * from "./noise.js";
export { NOISE_WGSL } from "./noise.wgsl.js";
export { contour, gradient, type Contour } from "./contour.js";
export * from "./bvh.js";
export * from "./container.js";
export { Rng, perlin3, worley3, fbm3 as perlinFbm3 } from "./rng.js";
export { Curve, Profile, type Ground, type Frame } from "./curve.js";
export * from "./query.js";
export * from "./text.js";
export * from "./building.js";
export * from "./shatter.js";
export * from "./masonry.js";
export * from "./harbour.js";
export * from "./ship.js";
