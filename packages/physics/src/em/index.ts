// EM: Maxwell's equations on a Yee grid in a PEC box, live (FdtdSolver, a Sim), with its layout,
// coefficients, CPU reference step and the closed forms it is checked against (yee.ts).
export { FdtdSolver, type FdtdOptions, type FdtdSource, type FieldVolume, type ProbeRecord } from "./solver.js";
export { cellFields, type CellFields } from "./fields.js";
export { decimate, frequencyGrid, peaks, spectrum, type Peak } from "./spectrum.js";
export {
  C0,
  EPS0,
  MU0,
  cavityFrequency,
  cellCount,
  liveEdge,
  murFactor,
  nodeCount,
  nodeIndex,
  stableDt,
  yeeCavityFrequency,
  yeeCoefficients,
  yeeState,
  yeeStepReference,
  slabTransmission,
  type YeeBoundary,
  type YeeInject,
  type YeeMaterials,
  type YeeState,
} from "./yee.js";
