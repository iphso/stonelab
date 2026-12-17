// Generic thermal core (CPU, closed-form, fast enough to run per UI edit):
//   materials   T-dependent solid conductivities (W, Inconel 718, Be) with Kirchhoff
//               transforms; molten-salt property sets (FLiBe: Romatoski, ORNL-4658, Sorbom)
//   slab        steady 1-D multilayer conduction, volumetric generation (uniform or
//               exponential), contact resistance, flux/temperature/convective faces
//   convection  Dittus-Boelter, Gnielinski, Petukhov friction, laminar plates, Ha/N
//   channel     single-phase coolant energy balance + pressure drop along a duct
//   axisym      steady axisymmetric (R, Z) conduction on a curvilinear band: k(T), sources,
//               mixed flux/film boundaries, multifrontal LU (ehd GridSolver / wasm kit)
// Nothing here is fusion-specific; blanket-thermal/ wires it to a blanket vessel.
export * from "./materials.js";
export * from "./slab.js";
export * from "./convection.js";
export * from "./channel.js";
export * from "./axisym.js";
