// Dimensional front end: a rectangular blanket channel (fluid, temperature, field, size,
// walls, flow) -> Ha, Re, N, wall conductance ratios, k_p, dp/dz, the velocity field, and
// optionally the fully developed heat transfer. Wraps duct.ts / heat.ts.
//
// Model limits (reported as warnings, not enforced): fully developed (no 3-D effects from
// manifolds, bends, field gradients or entrance length), inertialess and laminar (N >> 1,
// Re/Ha below the Hartmann-layer transition ~ 200-400), thin walls (t_w << a), uniform
// transverse field, constant properties at the given temperature, no buoyancy.

import { cvWidths, solveDuct, type DuctGridOptions, type DuctSolution } from "./duct.js";
import { solveHeat, type HeatSolution, type WallName } from "./heat.js";
import { FLUIDS, type FluidName, type Fluid } from "./materials.js";

export interface WallSpec {
  /** Wall thickness, m. */
  thickness: number;
  /** Wall electrical conductivity, S/m (e.g. WALL_SIGMA in materials.ts). */
  sigma: number;
}

export interface ChannelInput {
  fluid: FluidName | Fluid;
  /** Bulk temperature, K (properties evaluated here). */
  T: number;
  /** Fluid electrical conductivity override, S/m (required for fluids with sigma = null, e.g. FLiNaK). */
  sigma?: number;
  /** Transverse field magnitude, T. */
  B: number;
  /** Half-width along B (Hartmann-wall separation / 2), m. */
  a: number;
  /** Half-width across B (side-wall separation / 2), m. */
  b: number;
  /** Walls: one spec for all, or per wall family; or conductance ratios directly. */
  walls: WallSpec | { hartmann: WallSpec; side: WallSpec } | { cHartmann: number; cSide: number };
  /** Mean velocity, m/s, or volumetric flow rate, m^3/s (one of them). */
  velocity?: number;
  flowRate?: number;
  /** Channel length for the total pressure drop, m (default 1). */
  length?: number;
  grid?: DuctGridOptions;
  /** Fully developed heat transfer: wall heat fluxes into the fluid (W/m^2) and/or a volumetric
   * heating q'''(x, y) in W/m^3 with x, y in m measured from the duct centre (y along B). */
  heat?: { wallFlux?: Partial<Record<WallName, number>>; volumetric?: (x: number, y: number) => number };
}

export interface ChannelResult {
  props: { rho: number; mu: number; nu: number; sigma: number; k: number; cp: number; Pr: number };
  Ha: number;
  /** Re = U Dh / nu (hydraulic diameter), and Re_a = U a / nu. */
  Re: number;
  ReA: number;
  /** Interaction parameter N = Ha^2 / Re_a = sigma B^2 a / (rho U). */
  N: number;
  cHartmann: number;
  cSide: number;
  velocity: number;
  flowRate: number;
  kp: number;
  /** -dp/dz, Pa/m; total over `length`, Pa; ideal pumping power over `length`, W. */
  dpdz: number;
  dp: number;
  pumpingPower: number;
  /** Hartmann and side-layer thicknesses, m. */
  hartmannLayer: number;
  sideLayer: number;
  /** u/U at the duct nodes (x, y in m) -- the dimensionless field rescaled. */
  x: Float64Array;
  y: Float64Array;
  uOverU: Float64Array;
  umaxOverU: number;
  solution: DuctSolution;
  heat?: {
    solution: HeatSolution;
    /** Wall temperature minus bulk, K, per wall (mean and max), and the hot spot over bulk, K. */
    wallMinusBulk: Record<WallName, { mean: number; max: number }>;
    maxMinusBulk: number;
    /** Axial bulk temperature gradient, K/m. */
    dTbdz: number;
    /** Nu per heated wall, h Dh / k with h = q_w / (T_w,mean - T_b). */
    nu: Partial<Record<WallName, number>>;
  };
  warnings: string[];
  ms: number;
}

export function evaluateChannel(inp: ChannelInput): ChannelResult {
  const t0 = performance.now();
  const f = typeof inp.fluid === "string" ? FLUIDS[inp.fluid] : inp.fluid;
  const T = inp.T, warnings: string[] = [];
  if (T < f.range[0] || T > f.range[1]) warnings.push(`${f.name}: T = ${T.toFixed(0)} K outside the correlation range ${f.range[0]}-${f.range[1]} K`);
  if (inp.sigma === undefined && !f.sigma) throw new Error(`evaluateChannel: ${f.name} has no sourced electrical conductivity; pass sigma`);
  const rho = f.rho(T), mu = f.mu(T), sigma = inp.sigma ?? f.sigma!(T), k = f.k(T), cp = f.cp(T), nu = mu / rho;
  const { a, b, B } = inp;
  const lambda = b / a, area = 4 * a * b, Dh = 4 * area / (4 * (a + b));
  let cH: number, cS: number;
  const w = inp.walls;
  if ("cHartmann" in w) { cH = w.cHartmann; cS = w.cSide; }
  else {
    const hw = "hartmann" in w ? w.hartmann : w, sw = "hartmann" in w ? w.side : w;
    cH = hw.sigma * hw.thickness / (sigma * a);
    cS = sw.sigma * sw.thickness / (sigma * a);
    if (hw.thickness > 0.2 * a || sw.thickness > 0.2 * a) warnings.push("wall thickness > 0.2 a: the thin-wall condition is approximate");
  }
  const U = inp.velocity ?? (inp.flowRate !== undefined ? inp.flowRate / area : NaN);
  if (!(U > 0)) throw new Error("evaluateChannel: give velocity or flowRate > 0");
  const Ha = B * a * Math.sqrt(sigma / mu);
  const ReA = U * a / nu, Re = U * Dh / nu, N = Ha * Ha / ReA;
  const sol = solveDuct({ Ha, lambda, cHartmann: cH, cSide: cS, grid: inp.grid });
  // G = mu U / (a^2 umean*)
  const dpdz = mu * U / (a * a * sol.umean), L = inp.length ?? 1;
  if (Ha > 10 && N < 10) warnings.push(`N = ${N.toFixed(1)}: inertia not negligible; the inertialess fully developed solution may be off`);
  if (Ha > 10 && Re / Ha > 200) warnings.push(`Re/Ha = ${(Re / Ha).toFixed(0)} > 200: Hartmann layers may be turbulent (transition ~ 200-400); laminar model`);
  if (Ha <= 10 && Re > 2000) warnings.push(`Re = ${Re.toFixed(0)}: weak field and turbulent; laminar model not valid`);
  if (Ha > 1e5) warnings.push("Ha > 1e5: beyond the validated range (default grid checked against the series to Ha = 1e5)");
  const res: ChannelResult = {
    props: { rho, mu, nu, sigma, k, cp, Pr: mu * cp / k },
    Ha, Re, ReA, N, cHartmann: cH, cSide: cS, velocity: U, flowRate: U * area,
    kp: Ha > 0 ? dpdz / (sigma * U * B * B) : NaN, dpdz, dp: dpdz * L, pumpingPower: dpdz * L * U * area,
    hartmannLayer: Ha > 0 ? a / Ha : Infinity, sideLayer: Ha > 0 ? a / Math.sqrt(Ha) : Infinity,
    x: sol.x.map((v) => v * a), y: sol.y.map((v) => v * a), uOverU: sol.u.map((v) => v / sol.umean),
    umaxOverU: sol.umax / sol.umean, solution: sol, warnings, ms: 0,
  };
  if (inp.heat) {
    // nondimensionalise: theta = (T - Tb) k / (q0 a), q0 = 1 W/m^2 -> g = q_w, s = q''' a
    const hs = solveHeat(sol, { mode: "flux", wallFlux: inp.heat.wallFlux, volumetric: inp.heat.volumetric ? (x, y) => inp.heat!.volumetric!(x * a, y * a) * a : undefined });
    const scale = a / k;
    const wm = {} as Record<WallName, { mean: number; max: number }>, nuW: Partial<Record<WallName, number>> = {};
    let Qin = 0;
    for (const nm of ["bottom", "top", "left", "right"] as WallName[]) {
      wm[nm] = { mean: hs.walls[nm].mean * scale, max: hs.walls[nm].max * scale };
      if (hs.walls[nm].flux) nuW[nm] = hs.walls[nm].nu;
      Qin += (inp.heat.wallFlux?.[nm] ?? 0) * (nm === "bottom" || nm === "top" ? 2 * b : 2 * a);
    }
    if (inp.heat.volumetric) {
      const wx = cvWidths(sol.x), wy = cvWidths(sol.y);
      for (let j = 0; j < sol.y.length; j++) for (let i = 0; i < sol.x.length; i++) Qin += inp.heat.volumetric(sol.x[i]! * a, sol.y[j]! * a) * wx[i]! * wy[j]! * a * a;
    }
    res.heat = { solution: hs, wallMinusBulk: wm, maxMinusBulk: hs.maxTheta * scale, dTbdz: Qin / (rho * cp * U * area), nu: nuW };
  }
  res.ms = performance.now() - t0;
  return res;
}

