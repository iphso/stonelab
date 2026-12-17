// Neutron transport for fusion blankets: multigroup delta-tracking Monte Carlo on an
// axisymmetric VV + immersion-blanket geometry, with cross sections exported from
// OpenMC (our neutpack exporter).
export { parseNeutpack, type Neutpack, type NeutpackManifest, type MgCell, type LibraMeta, type PhotonCell, type PhotonManifest } from "./neutpack.js";
export { BlanketGeometry, RasterGeometry, libraGeometry, layerGap, SAFE_SHRINK, SAFE_MARGIN, type PointSource, EXAMPLE_BLANKET, REGIONS, OUTSIDE, PLASMA, BORE, signedDistance, millerPolygon, type BlanketParams } from "./geometry.js";
export { transportReference, photonsAvailable, PHOTON_KAPPA, PHOTON_FORK, plasmaRings, boschHaleDT, tbr, HistoryRng, pcgHash, pcgOut, sampleMu, rotate, DEFAULT_FILL, type TransportTallies, type RegionFill } from "./reference.js";
export { vvThermal, millerArea, kInconel718, kTungsten, FLIBE, type ThermalInputs, type ThermalResult, type FlibeProps } from "./thermal.js";
export { GpuTransport, NEUTRON_WORKGROUP, ACT_GC, TF_FACE_CM, TF_HALF_H_CM, type GpuTallies, type MapGrid, type PortSpec, type SpectraSpec } from "./gpu.js";
export { evaluateDesign, metricsFrom, regionVolumes, BREEDERS, TF_FLUENCE_LIMIT, type Breeder, type BlanketDesign, type BlanketMetrics } from "./design.js";
export { tritiumField, tankOpenings, clearTankFlowCache, libraRelease, TRITIUM_DEFAULTS, FLIBE_SOLUBILITY, FLIBE_DIFFUSIVITY, INCONEL_PERMEABILITY, arr, type TritiumOptions, type TritiumResult, type TankFlowModel, type TankLayout, type Arrhenius } from "./tritium.js";
export * from "./damage.js";
export { ConformalGeometry, CONFORMAL_DEFAULTS, conformalSource, evalSurface, millerSurface, scaleSurface, type ConformalLayers, type ConformalOptions, type FourierSurface } from "./conformal.js";
export { evaluateConformal, conformalMetrics, type ConformalDesign, type ConformalMetrics } from "./conformal-design.js";
export * from "./activation.js";
export { requiredTbr, doublingTime, burnRateKgPerS, FUEL_CYCLE_DEFAULTS, type FuelCycleParams, type FuelCycleResult } from "./fuelcycle.js";
