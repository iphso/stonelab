/** Float64 numerics shared by the CPU-side solvers and references: splines, adaptive ODEs,
 * planar polygons. (Sparse direct solves live in ehd/sparse.ts and wasm-compute-kit.) */
export * from "./spline";
export * from "./ode";
export * from "./geom2d";
export * from "./implicit1d";
export * from "./adapt1d";
export * from "./contour";
export * from "./anderson";
