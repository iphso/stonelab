// Smolentsev et al. 2015, "An approach to verification and validation of MHD codes for fusion
// applications", Fusion Eng. Des. 100:65-72, Table I (read in the accepted manuscript draft on
// Scipedia). Problem A: fully developed laminar flow in a square duct. Their Ha uses the half-width
// along B (= our a), and Q = integral of u / (b^2 (-dP/dx)/(rho nu)) over the section scaled to
// [-1, 1]^2, i.e. Q = 4 lambda umean* (lambda = 1 here). "Numerical" is Smolentsev 2005's code on a
// 99 x 99 stretched mesh. Problems B-E (3-D fringing field ALEX, Q2D turbulence Burr 2000, 3-D
// turbulence, buoyant convection) are 3-D / turbulent / time-dependent and published as figures
// only -- out of scope for this module.
export interface Benchmark {
  id: string; Ha: number; lambda: number; cH: number; cS: number;
  QAnalytical: number; QNumericalSmolentsev2005: number;
}
const A = (id: string, Ha: number, cH: number, Qa: number, Qn: number): Benchmark =>
  ({ id, Ha, lambda: 1, cH, cS: 0, QAnalytical: Qa, QNumericalSmolentsev2005: Qn });
export const SMOLENTSEV_2015: Benchmark[] = [
  A("A1", 500, 0, 7.680e-3, 7.679e-3),
  A("A1", 5000, 0, 7.902e-4, 7.902e-4),
  A("A1", 10000, 0, 3.965e-4, 3.965e-4),
  A("A1", 15000, 0, 2.648e-4, 2.648e-4),
  A("A2", 500, 0.01, 1.405e-3, 1.401e-3),
  A("A2", 5000, 0.01, 1.907e-5, 1.896e-5),
  A("A2", 10000, 0.01, 5.169e-6, 5.139e-6),
  A("A2", 15000, 0.01, 2.425e-6, 2.404e-6),
];
