// Quasi-two-dimensional (Sommeria & Moreau 1982, "SM82") model of the core flow in a
// channel with Hartmann walls perpendicular to B: velocities averaged along B obey 2-D
// Navier-Stokes plus a linear Hartmann braking term,
//   du/dt + (u . grad) u = -grad p / rho + nu lap_perp u - u / tau_H,
//   tau_H = a^2 / (nu K_H),  K_H = 1 / umean* of 1-D Hartmann flow between walls of conductance
//   c_H (analytic.ts hartmannBraking; K_H = Ha (1 + c_H Ha)/(1 + c_H) for Ha >> 1, the SM82
//   value K_H = Ha for insulating walls).
// Here: the fully developed, laminar, inertialess limit across the channel (x perpendicular
// to B, between the side walls) -- one ODE, solved exactly -- and a depth-averaged energy
// equation for the same channel. SM82 is exact for the Hartmann-layer braking and gets the
// side-layer thickness right (a/sqrt(K_H) ~ a Ha^-1/2) but not its internal structure (no
// Shercliff 0.852 constant, no Hunt jets: side walls are treated as no-slip and insulating),
// so it is a model for wide channels (lambda >> Ha^-1/2), compared against the 2-D solver
// in the validation.

import { hartmannBraking } from "./analytic.js";

export interface Q2DProblem {
  Ha: number;
  lambda: number;
  /** Hartmann-wall conductance ratio (side walls insulating in this model). */
  cHartmann: number;
}

export interface Q2DSolution {
  KH: number;
  /** Side-layer thickness by a: 1/sqrt(KH). */
  sideLayer: number;
  umean: number;
  kp: number;
  /** u*(x), x in [-lambda, lambda] (depth-averaged, same scaling as duct.ts). */
  u(x: number): number;
}

export function q2dDuct(p: Q2DProblem): Q2DSolution {
  const KH = hartmannBraking(p.Ha, p.cHartmann), m = Math.sqrt(KH), L = p.lambda;
  // u'' - KH u = -1, u(+-L) = 0
  const ml = m * L;
  const umean = (1 - Math.tanh(ml) / ml) / KH;
  return {
    KH, sideLayer: 1 / m, umean, kp: p.Ha > 0 ? 1 / (p.Ha * p.Ha * umean) : NaN,
    // cosh(m x)/cosh(m L) written with decaying exponentials (finite at any m L)
    u: (x) => (1 - (Math.exp(m * (Math.abs(x) - L)) + Math.exp(-m * (Math.abs(x) + L))) / (1 + Math.exp(-2 * ml))) / KH,
  };
}

export interface Q2DHeatOptions {
  /** Flux into the fluid at x = -lambda and x = +lambda (side walls), nondimensional as in heat.ts. */
  fluxLeft?: number;
  fluxRight?: number;
  /** Depth-averaged volumetric heating s(x). */
  volumetric?: (x: number) => number;
  /** Cells across the channel (default 400). */
  n?: number;
}

/** Fully developed depth-averaged temperature across the channel (Hartmann walls adiabatic,
 * T uniform along B -- valid when conduction along B is fast, i.e. not for heated Hartmann walls):
 * theta'' = (u/umean) S - s(x), all heat carried off axially. Returns theta - theta_b at the walls
 * and the hot spot. Finite volumes, uniform grid, tridiagonal solve. */
export function q2dHeat(sol: Q2DSolution, lambda: number, o: Q2DHeatOptions) {
  const n = o.n ?? 400, h = 2 * lambda / n;
  const x = Array.from({ length: n }, (_, i) => -lambda + (i + 0.5) * h);
  const s = x.map((xi) => (o.volumetric ? o.volumetric(xi) : 0));
  const gL = o.fluxLeft ?? 0, gR = o.fluxRight ?? 0;
  const S = (s.reduce((a, v) => a + v * h, 0) + gL + gR) / (2 * lambda);
  // cell-averaged velocity weights (exact integral of u over each cell would be better at huge KH;
  // use 8-point midpoint sub-sampling)
  const uc = x.map((xi) => { let a = 0; for (let k = 0; k < 8; k++) a += sol.u(xi - h / 2 + (k + 0.5) * h / 8); return a / 8; });
  const um = uc.reduce((a, v) => a + v, 0) / n;
  // tridiagonal: (theta_{i+1} - 2 theta_i + theta_{i-1})/h^2 = rhs_i, Neumann walls with flux g
  const a = new Float64Array(n), b = new Float64Array(n), c = new Float64Array(n), r = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    r[i] = (uc[i]! / um * S - s[i]!) * h;
    if (i > 0) { a[i] = 1 / h; b[i] -= 1 / h; }
    if (i < n - 1) { c[i] = 1 / h; b[i] -= 1 / h; }
  }
  r[0] = r[0]! - gL; r[n - 1] = r[n - 1]! - gR;
  // pure Neumann: pin the middle cell
  const pin = n >> 1;
  a[pin] = 0; c[pin] = 0; b[pin] = 1; r[pin] = 0;
  // Thomas with the pinned row (still tridiagonal)
  for (let i = 1; i < n; i++) { const w = a[i]! / b[i - 1]!; b[i] = b[i]! - w * c[i - 1]!; r[i] = r[i]! - w * r[i - 1]!; }
  const th = new Float64Array(n);
  th[n - 1] = r[n - 1]! / b[n - 1]!;
  for (let i = n - 2; i >= 0; i--) th[i] = (r[i]! - c[i]! * th[i + 1]!) / b[i]!;
  let tb = 0; for (let i = 0; i < n; i++) tb += uc[i]! * th[i]!; tb /= um * n;
  // wall values: extrapolate with the wall flux (theta_w = theta_0 + g h/2)
  const wallLeft = th[0]! + gL * h / 2 - tb, wallRight = th[n - 1]! + gR * h / 2 - tb;
  let maxTheta = Math.max(wallLeft, wallRight);
  for (let i = 0; i < n; i++) maxTheta = Math.max(maxTheta, th[i]! - tb);
  const Dh = 4 * (4 * lambda) / (4 * (1 + lambda));
  return { x, theta: Array.from(th, (v) => v - tb), wallLeft, wallRight, maxTheta, nuLeft: gL ? gL * Dh / wallLeft : NaN, nuRight: gR ? gR * Dh / wallRight : NaN };
}
