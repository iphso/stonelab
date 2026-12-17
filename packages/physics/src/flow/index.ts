// Generic flow core (CPU, sparse direct solves on the EHD tier's GridSolver):
//   rans   steady incompressible axisymmetric (R, Z) RANS on a masked uniform grid: exact
//          continuity through a stream-function formulation, full stress divergence,
//          k-epsilon with log-law wall functions (or laminar), openings with given velocity
// Nothing here is domain-specific; neutron/tritium.ts wires it to the blanket tank.
export * from "./rans.js";
export * from "./drift.js";
export * from "./species.js";
