// Tritium in the salt: where it is bred (the transport's (R, Z) map), how the FLiBe
// carries it through the tank, and what permeates out through the tank wall.
//
//   flow:      flowModel "rans" (default): steady axisymmetric k-epsilon RANS through the
//              tank (flow/rans.ts: stream-function form, so the face fluxes are exactly
//              divergence-free; log-law walls, the VV an obstacle), D = D_mol + nu_t / Sc_t
//              (Sc_t = 0.5 as in the FESTIM ARC study, which found turbulent diffusion
//              dominant). The converged flow is cached per tank geometry, grid, layout and
//              flow rate, and a new flow starts from the nearest cached one.
//              flowModel "potential" (the original): potential flow inlet -> outlet, no
//              recirculation, algebraic eddy viscosity nu_t = C_mu^1/4 sqrt(3/2) I |u| l,
//              l = min(kappa y, l_max)
//   layout:    "series" (default): the VV cooling channel exhausts into the tank (Sorbom
//              2015 5.4.2; the "interconnect" of Dark et al. 2026), so the tank's inflow is
//              a ~2 m/s jet off the VV's lower inboard side carrying the channel's tritium,
//              and it leaves through a slot in the roof on the inboard side.
//              "distributed" (the original): inflow spread over the whole tank floor,
//              outflow over the whole roof; the channel's tritium counted straight into the
//              outlet stream.
//   transport: steady finite-volume advection-diffusion on the flow's face fluxes, source =
//              the bred tritium; inlet salt arrives clean (perfect extraction, as FESTIM)
//   loss:      Sieverts-law permeation through the Inconel tank wall,
//              J = (Phi / d) sqrt(p) H atoms, p = c / K_H (Henry's law in the salt); the
//              sqrt makes it nonlinear, so the wall term is relinearised a few times
//
// Solved with the EHD tier's sparse grid solver (multifrontal LU, nested dissection).

import { GridSolver, type Layout } from "../ehd/linsolve.js";
import { SparseBuilder } from "../ehd/sparse.js";
import { balanceOpenings, solveRans, type AxiGrid, type Opening, type RansOptions, type RansResult } from "../flow/rans.js";
import { FLIBE_SETS } from "../thermal/materials.js";
import { BlanketGeometry, REGIONS } from "./geometry.js";
import type { MapGrid } from "./gpu.js";

const KB_EV = 8.617333e-5;
const NA = 6.02214076e23;
const T_G_PER_MOL = 3.01605;

/** Arrhenius fit, pre * exp(-E / kT). */
export interface Arrhenius { pre: number; E: number; source: string }
export const arr = (a: Arrhenius, T: number) => a.pre * Math.exp(-a.E / (KB_EV * T));

/** h-transport-materials (MIT license) entries, in its units (particles = H atoms). */
export const FLIBE_SOLUBILITY: Record<string, Arrhenius> = {
  calderoni2008: { pre: 4.7574912004e22, E: 0.3627494379691761, source: "Calderoni 2008, T (FLiBe, m^-3 Pa^-1)" },
  nakamura2015: { pre: 4.9971264703835186e26, E: 1.101398848286302, source: "Nakamura 2015, H" },
  field1967: { pre: 2.9492682875717094e18, E: -0.2601895375251655, source: "Field 1967, H" },
  malinauskas1974: { pre: 1.742273577990966e19, E: 0.3330440319517769, source: "Malinauskas 1974, H" },
};
export const FLIBE_DIFFUSIVITY: Arrhenius = { pre: 6.75e-6, E: 0.615, source: "as the FESTIM ARC study (m^2/s)" };
export const INCONEL_PERMEABILITY: Record<string, Arrhenius> = {
  kishimoto1985: { pre: 4.4506239887065485e17, E: 0.66, source: "Kishimoto 1985, Inconel 600, H (m^-1 Pa^-0.5 s^-1)" },
  masui1978: { pre: 5.5490206483342086e17, E: 0.6851528470204548, source: "Masui 1978, Inconel 600, H" },
};

export type TankFlowModel = "potential" | "rans";
export type TankLayout = "distributed" | "series";

export interface TritiumOptions {
  /** Volumetric salt flow through the tank, m^3/s. */
  flow: number;
  /** Mean salt temperature, K. */
  T: number;
  /** "rans" (k-epsilon, recirculating) or "potential" (the original, no recirculation). */
  flowModel: TankFlowModel;
  /** Inlet/outlet arrangement (see the header). Default: "series" for rans, "distributed" for potential. */
  layout?: TankLayout;
  /** Where the VV channel's tritium goes: "inflow" (it enters the tank with the inflow) or
   * "outlet" (straight to the outlet stream). Default: "inflow" for "series", "outlet" for "distributed". */
  channelTritium?: "inflow" | "outlet";
  /** series: the interconnect's poloidal angle on the VV (deg, counter-clockwise from the
   * outboard midplane about (R0, 0)) and slot width (m); the roof outlet's width (m) and
   * centre radius (m; default: against the inboard tank wall). */
  jetDeg: number; jetWidth: number; outletWidth: number; outletR?: number;
  /** RANS inflow turbulence intensity and length scale (m; default 0.07 x hydraulic diameter 2 jetWidth). */
  inletIntensity: number; inletLength?: number;
  /** Overrides for the RANS solver (closure constants, tolerances). */
  rans?: Partial<RansOptions>;
  /** Advection of the tritium: "upwind" or "hybrid" (central where the cell Peclet < 2). Default: hybrid for rans, upwind for potential (as originally). */
  scheme?: "upwind" | "hybrid";
  /** Potential flow only: mixing-length turbulence intensity and cap, m. */
  turbulenceIntensity: number;
  lMax: number;
  Sct: number;
  solubility: keyof typeof FLIBE_SOLUBILITY;
  permeability: keyof typeof INCONEL_PERMEABILITY;
  /** Coarsen the transport's map grid by this factor. */
  coarsen: number;
}
export const TRITIUM_DEFAULTS: TritiumOptions = {
  flow: 1.08, T: 850, flowModel: "rans", jetDeg: 235, jetWidth: 0.04, outletWidth: 0.2,
  inletIntensity: 0.1, turbulenceIntensity: 0.1, Sct: 0.5, lMax: 0.07,
  solubility: "calderoni2008", permeability: "kishimoto1985", coarsen: 2,
};

export interface TritiumResult {
  grid: { r0: number; z0: number; h: number; nr: number; nz: number }; // cm, like MapGrid
  /** Concentration, atoms/m^3, per grid cell (NaN outside the salt). */
  c: Float64Array;
  /** Speed |u|, m/s, and effective diffusivity, m^2/s, per cell. */
  speed: Float64Array;
  dEff: Float64Array;
  /** Cell-centre velocity components, m/s (NaN outside the salt). */
  ur: Float64Array; uz: Float64Array;
  bredPerS: number;
  /** Bred in the VV channel (routed per channelTritium). */
  channelPerS: number;
  outletPerS: number;
  permeationPerS: number;
  inventoryMg: number;
  /** Outlet-averaged concentration, mg/m^3. */
  outletMgPerM3: number;
  /** Production - outlet - permeation, relative. */
  balance: number;
  saltM3: number;
  /** RANS: salt in gaps under two cells wide, left out of the flow (its tritium goes to the nearest resolved cell), m^3. */
  unresolvedM3: number;
  /** Fraction of the inventory in cells whose diffusivity is under 1e-3 of the tank median (collapsed turbulence). */
  stagnantFraction: number;
  /** Plain-language caveats for this design (empty when none apply). */
  warnings: string[];
  /** Salt turnover V / Q and the inventory over the production rate (mean time a bred atom stays), s. */
  turnoverS: number;
  meanStayS: number;
  flowModel: TankFlowModel;
  layout: TankLayout;
  /** RANS: Picard steps, converged, max |div u|, whether the flow came from the cache, flow solve seconds. */
  flowInfo: { iterations: number; converged: boolean; divergence: number; cached: boolean; seconds: number } | null;
  seconds: number;
}

/** Converged tank flows, most recent last (a design sweep revisits a few geometries). */
const FLOW_CACHE: { key: string; topo: string; lay: string; flow: number; r: RansResult }[] = [];
const FLOW_CACHE_MAX = 12; // ~1.3 MB each on the 4 cm grid; a 9-point parameter sweep fits
/** Forget the cached tank flows. */
export function clearTankFlowCache(): void { FLOW_CACHE.length = 0; }

/**
 * Steady tritium field in the tank. `map` is the transport's (R, Z) tally (per source
 * neutron, [2k+1] = tritium atoms), `sourceRate` neutrons/s.
 */
export function tritiumField(
  geom: BlanketGeometry, mapGrid: MapGrid, map: Float64Array, sourceRate: number, opts: Partial<TritiumOptions> = {},
): TritiumResult {
  const t0 = performance.now();
  const o = { ...TRITIUM_DEFAULTS, ...opts };
  const rans = o.flowModel === "rans";
  const tankLayout: TankLayout = o.layout ?? (rans ? "series" : "distributed");
  const series = tankLayout === "series";
  const channelIn = (o.channelTritium ?? (series ? "inflow" : "outlet")) === "inflow";
  const scheme = o.scheme ?? (rans ? "hybrid" : "upwind");
  const k = Math.max(1, Math.round(o.coarsen));
  const nr = Math.floor(mapGrid.nr / k), nz = Math.floor(mapGrid.nz / k);
  const hc = mapGrid.h * k, h = hc / 100; // cm, m
  const r0 = mapGrid.r0, z0 = mapGrid.z0;
  const BL = REGIONS.indexOf("blanket"), CH = REGIONS.indexOf("channel");
  // salt cells and the bred-tritium source (atoms/s) on the coarse grid
  const fluid = new Int32Array(nr * nz).fill(-1);
  const src = new Float64Array(nr * nz);
  let nf = 0, channelPerS = 0, bred = 0;
  const salt = new Uint8Array(nr * nz);
  for (let j = 0; j < nz; j++) for (let i = 0; i < nr; i++) {
    const R = r0 + (i + 0.5) * hc, Z = z0 + (j + 0.5) * hc;
    if (geom.region(R, Z) === BL) salt[j * nr + i] = 1;
  }
  // RANS: salt in gaps at most two cells wide (a wedge where the VV nearly touches the tank
  // wall, a thin inboard tank, a staircase tooth) is below what the flow can resolve: wall
  // functions on both sides damp it, k collapses, and its tritium would sit there on molecular
  // diffusion alone (10^2-10^4 x the bulk concentration; buoyancy, which would stir a heated
  // gap, is not modelled). Such cells are peeled off until none is left, and what they breed
  // goes to the nearest resolved salt cell; unresolvedM3 reports the volume.
  const redirect = new Int32Array(nr * nz).fill(-1);
  let unresolved = 0;
  if (rans) {
    const S_ = (i: number, j: number) => i >= 0 && j >= 0 && i < nr && j < nz && salt[j * nr + i] === 1;
    const run = (i: number, j: number, di: number, dj: number) => { let n = 0; while (S_(i + (n + 1) * di, j + (n + 1) * dj) && n < 3) n++; return n; };
    const peeled: number[] = [];
    for (let changed = true; changed;) {
      changed = false;
      for (let j = 0; j < nz; j++) for (let i = 0; i < nr; i++) {
        if (!S_(i, j)) continue;
        if (1 + run(i, j, -1, 0) + run(i, j, 1, 0) <= 2 || 1 + run(i, j, 0, -1) + run(i, j, 0, 1) <= 2) { salt[j * nr + i] = 0; peeled.push(j * nr + i); changed = true; }
      }
    }
    // nearest resolved cell through the peeled ones (breadth first)
    const q: number[] = [];
    const isPeeled = new Uint8Array(nr * nz);
    for (const c of peeled) isPeeled[c] = 1;
    for (let c = 0; c < nr * nz; c++) if (salt[c]) { redirect[c] = c; }
    for (const c of peeled) {
      const i = c % nr, j = (c / nr) | 0;
      for (const [di, dj] of [[1, 0], [-1, 0], [0, 1], [0, -1]] as const) {
        const ii = i + di, jj = j + dj;
        if (ii >= 0 && jj >= 0 && ii < nr && jj < nz && salt[jj * nr + ii]) { redirect[c] = jj * nr + ii; q.push(c); break; }
      }
    }
    for (let h0 = 0; h0 < q.length; h0++) {
      const c = q[h0]!, i = c % nr, j = (c / nr) | 0;
      for (const [di, dj] of [[1, 0], [-1, 0], [0, 1], [0, -1]] as const) {
        const ii = i + di, jj = j + dj, x = jj * nr + ii;
        if (ii >= 0 && jj >= 0 && ii < nr && jj < nz && isPeeled[x] && redirect[x] < 0) { redirect[x] = redirect[c]!; q.push(x); }
      }
    }
    for (const c of peeled) unresolved += 2 * Math.PI * (r0 + ((c % nr) + 0.5) * hc) / 100 * (hc / 100) ** 2;
  }
  for (let c = 0; c < nr * nz; c++) if (salt[c]) fluid[c] = nf++;
  for (let jj = 0; jj < mapGrid.nz; jj++) for (let ii = 0; ii < mapGrid.nr; ii++) {
    const t = map[2 * (jj * mapGrid.nr + ii) + 1]! * sourceRate;
    if (t === 0) continue;
    const R = mapGrid.r0 + (ii + 0.5) * mapGrid.h, Z = mapGrid.z0 + (jj + 0.5) * mapGrid.h;
    const reg = geom.region(R, Z);
    bred += t;
    if (reg === CH) { channelPerS += t; continue; }
    const i = Math.min(nr - 1, Math.floor(ii / k)), j = Math.min(nz - 1, Math.floor(jj / k));
    if (fluid[j * nr + i]! >= 0) src[j * nr + i] += t;
    else if (redirect[j * nr + i]! >= 0) src[redirect[j * nr + i]!] += t; // a peeled sliver's
    else channelPerS += t; // a fine salt cell whose coarse cell is not salt: carried with the channel's
  }
  const cellI = new Int32Array(nf), cellJ = new Int32Array(nf);
  const R_ = new Float64Array(nf);
  for (let j = 0; j < nz; j++) for (let i = 0; i < nr; i++) {
    const a = fluid[j * nr + i]!;
    if (a < 0) continue;
    cellI[a] = i; cellJ[a] = j; R_[a] = (r0 + (i + 0.5) * hc) / 100;
  }
  const layout: Layout = { cellI, cellJ, ni: nr, nj: nz, periodicJ: false };
  const vol = (a: number) => 2 * Math.PI * R_[a]! * h * h;
  // faces between salt cells: r faces (area 2 pi R_f h) and z faces (2 pi R h)
  type Face = { a: number; b: number; G: number; area: number; isR: boolean };
  const faces: Face[] = [];
  const edgeWall = new Float64Array(nf); // tank-wall (domain edge) area per cell
  const floor = new Float64Array(nf), roof = new Float64Array(nf); // face areas
  for (let j = 0; j < nz; j++) for (let i = 0; i < nr; i++) {
    const a = fluid[j * nr + i]!;
    if (a < 0) continue;
    const R = R_[a]!;
    if (i + 1 < nr && fluid[j * nr + i + 1]! >= 0) { const Rf = (r0 + (i + 1) * hc) / 100; faces.push({ a, b: fluid[j * nr + i + 1]!, G: 2 * Math.PI * Rf, area: 2 * Math.PI * Rf * h, isR: true }); }
    if (j + 1 < nz && fluid[(j + 1) * nr + i]! >= 0) faces.push({ a, b: fluid[(j + 1) * nr + i]!, G: 2 * Math.PI * R, area: 2 * Math.PI * R * h, isR: false });
    if (j === 0) floor[a] = 2 * Math.PI * R * h;
    if (j === nz - 1) roof[a] = 2 * Math.PI * R * h;
    if (i === 0) edgeWall[a] += 2 * Math.PI * ((r0) / 100) * h;
    if (i === nr - 1) edgeWall[a] += 2 * Math.PI * ((r0 + nr * hc) / 100) * h;
  }
  const S = new Float64Array(nf);
  for (let a = 0; a < nf; a++) S[a] = src[cellJ[a]! * nr + cellI[a]!]!;
  const solver = new GridSolver(layout);

  // ---- the flow: F per face (m^3/s, a -> b), inflow / outflow per cell (m^3/s), D per cell
  let F: Float64Array;
  const inF = new Float64Array(nf), outF = new Float64Array(nf);
  const wallArea = new Float64Array(nf); // permeating tank wall
  const ur = new Float64Array(nr * nz).fill(NaN), uz = new Float64Array(nr * nz).fill(NaN);
  const D = new Float64Array(nf);
  const Dmol = arr(FLIBE_DIFFUSIVITY, o.T);
  let flowInfo: TritiumResult["flowInfo"] = null;
  if (!rans) {
    // potential flow: sum G (phi_a - phi_b) + G_out phi_a = q_in, in over the floor, out over the roof
    if (series) throw new Error("tritiumField: the potential-flow path has only the distributed layout");
    const floorTotal = floor.reduce((x, y) => x + y, 0);
    // the floor and roof are tank wall too, apart from the inlet/outlet openings (Sorbom: 18 x 0.3 m^2)
    const openFrac = Math.min(1, 5.4 / floorTotal);
    for (let a = 0; a < nf; a++) wallArea[a] = edgeWall[a]! + (floor[a]! + roof[a]!) * (1 - openFrac);
    const A = new SparseBuilder(nf);
    const rhs = new Float64Array(nf);
    for (const f of faces) { A.add(f.a, f.a, f.G); A.add(f.b, f.b, f.G); A.add(f.a, f.b, -f.G); A.add(f.b, f.a, -f.G); }
    for (let a = 0; a < nf; a++) {
      if (roof[a]! > 0) A.add(a, a, 2 * roof[a]! / h); // phi = 0 half a cell beyond the top
      if (floor[a]! > 0) rhs[a] += (o.flow * floor[a]!) / floorTotal;
    }
    const phi = solver.solve(A.toCSC(), rhs);
    F = Float64Array.from(faces, (f) => f.G * (phi[f.a]! - phi[f.b]!));
    for (let a = 0; a < nf; a++) {
      if (roof[a]! > 0) outF[a] = (2 * roof[a]! / h) * phi[a]!;
      if (floor[a]! > 0) inF[a] = (o.flow * floor[a]!) / floorTotal;
    }
    // cell velocity from face fluxes
    const vr = new Float64Array(nf), vz = new Float64Array(nf);
    faces.forEach((f, q) => { const v = F[q]! / f.area; (f.isR ? vr : vz)[f.a] += v / 2; (f.isR ? vr : vz)[f.b] += v / 2; });
    for (let a = 0; a < nf; a++) {
      if (floor[a]! > 0) vz[a] += (o.flow / floorTotal) / 2;
      if (roof[a]! > 0) vz[a] += outF[a]! / roof[a]! / 2;
    }
    // wall distance (chamfer BFS from non-salt cells and the domain edge) for the mixing length
    const dist = new Float64Array(nr * nz).fill(Infinity);
    for (let j = 0; j < nz; j++) for (let i = 0; i < nr; i++) {
      const c = j * nr + i;
      if (fluid[c]! < 0) dist[c] = 0;
      else if (i === 0 || j === 0 || i === nr - 1 || j === nz - 1) dist[c] = 0.5;
    }
    for (let pass = 0; pass < 2; pass++) {
      const order = pass === 0 ? [...Array(nr * nz).keys()] : [...Array(nr * nz).keys()].reverse();
      for (const c of order) {
        const i = c % nr, j = (c / nr) | 0;
        for (const [di, dj, w] of [[-1, 0, 1], [1, 0, 1], [0, -1, 1], [0, 1, 1], [-1, -1, 1.414], [1, 1, 1.414], [-1, 1, 1.414], [1, -1, 1.414]] as const) {
          const ii = i + di, jj = j + dj;
          if (ii < 0 || jj < 0 || ii >= nr || jj >= nz) continue;
          dist[c] = Math.min(dist[c]!, dist[jj * nr + ii]! + w);
        }
      }
    }
    for (let a = 0; a < nf; a++) {
      const c = cellJ[a]! * nr + cellI[a]!;
      const u = Math.hypot(vr[a]!, vz[a]!);
      const l = Math.min(0.41 * dist[c]! * h, o.lMax);
      D[a] = Dmol + 0.5477 * Math.sqrt(1.5) * o.turbulenceIntensity * u * l / o.Sct;
      ur[c] = vr[a]!; uz[c] = vz[a]!;
    }
  } else {
    // ---- RANS on the same cells
    const g: AxiGrid = { r0: r0 / 100, z0: z0 / 100, h, nr, nz, fluid: Uint8Array.from(fluid, (x) => (x >= 0 ? 1 : 0)) };
    const openings = tankOpenings(geom, g, { ...o, layout: tankLayout });
    const fl = FLIBE_SETS.romatoski2017;
    const nu = fl.mu(o.T) / fl.rho(o.T);
    // tol 3e-4: the inventory is within 0.2% of a 1e-4 solve (ARC baseline and three geometry
    // warm starts), for ~25% fewer Picard steps
    const ro: Partial<RansOptions> = {
      nu, tol: 3e-4, intensity: o.inletIntensity, length: o.inletLength ?? 0.07 * 2 * (series ? o.jetWidth : h), ...o.rans,
    };
    const lay = JSON.stringify([tankLayout, o.jetDeg, o.jetWidth, o.outletWidth, o.outletR ?? null, hc]);
    const topo = JSON.stringify([geom.p, r0, z0, nr, nz, lay]);
    const key = JSON.stringify([topo, o.flow, +nu.toPrecision(2), ro.intensity, ro.length, o.rans ?? null]);
    let hit = FLOW_CACHE.findIndex((e) => e.key === key);
    let fr: RansResult, cached = hit >= 0;
    if (hit >= 0) {
      const e = FLOW_CACHE.splice(hit, 1)[0]!;
      FLOW_CACHE.push(e);
      fr = e.r;
    } else {
      // warm start from the most recent flow on the same tank (else on any tank: resampled onto
      // this grid), scaled to this flow rate
      hit = FLOW_CACHE.map((e) => e.topo).lastIndexOf(topo);
      if (hit < 0) hit = FLOW_CACHE.map((e) => e.lay).lastIndexOf(lay);
      let init: RansResult | undefined;
      if (hit >= 0) {
        const e = FLOW_CACHE[hit]!, s = o.flow / e.flow;
        init = { ...e.r, u: e.r.u.map((x) => x * s), w: e.r.w.map((x) => x * s), psi: e.r.psi.map((x) => x * s),
          k: e.r.k.map((x) => x * s * s), eps: e.r.eps.map((x) => x * s * s * s), nut: e.r.nut.map((x) => x * s) };
      }
      fr = solveRans(g, openings, { ...ro, nu: ro.nu ?? nu, init });
      FLOW_CACHE.push({ key, topo, lay, flow: o.flow, r: fr });
      if (FLOW_CACHE.length > FLOW_CACHE_MAX) FLOW_CACHE.shift();
    }
    flowInfo = { iterations: fr.iterations, converged: fr.converged, divergence: fr.divergence, cached, seconds: cached ? 0 : fr.seconds };
    const rf = (i: number, j: number) => j * (nr + 1) + i, zf = (i: number, j: number) => j * nr + i;
    F = Float64Array.from(faces, (f) => {
      const i = cellI[f.a]!, j = cellJ[f.a]!;
      return f.isR ? fr.u[rf(i + 1, j)]! * f.area : fr.w[zf(i, j + 1)]! * f.area;
    });
    // openings: per-cell in/outflow; the roof/floor outside the openings is tank wall
    const isOpenZ = new Uint8Array(nr * (nz + 1));
    for (const op of openings) {
      const fl_ = op.dir === "r" ? op.i < nr && fluid[op.j * nr + op.i]! >= 0 : op.j < nz && fluid[op.j * nr + op.i]! >= 0;
      const ci = op.dir === "r" ? (fl_ ? op.i : op.i - 1) : op.i, cj = op.dir === "z" ? (fl_ ? op.j : op.j - 1) : op.j;
      const a = fluid[cj * nr + ci]!;
      const area = op.dir === "r" ? 2 * Math.PI * (g.r0 + op.i * h) * h : 2 * Math.PI * (g.r0 + (op.i + 0.5) * h) * h;
      const q = op.v * area * (fl_ ? 1 : -1); // into the fluid
      if (q > 0) inF[a] += q; else outF[a] -= q;
      if (op.dir === "z") isOpenZ[zf(op.i, op.j)] = 1;
    }
    // distributed: the smeared floor/roof openings stand for Sorbom's 18 x 0.3 m^2 ports, so the
    // rest of the floor and roof permeates, as on the potential-flow path
    const openFrac = series ? 1 : Math.min(1, 5.4 / floor.reduce((x, y) => x + y, 0));
    for (let a = 0; a < nf; a++) {
      const i = cellI[a]!, j = cellJ[a]!;
      wallArea[a] = edgeWall[a]!;
      if (j === 0) wallArea[a] += floor[a]! * (isOpenZ[zf(i, 0)] ? 1 - openFrac : 1);
      if (j === nz - 1) wallArea[a] += roof[a]! * (isOpenZ[zf(i, nz)] ? 1 - openFrac : 1);
      const c = j * nr + i;
      ur[c] = 0.5 * (fr.u[rf(i, j)]! + fr.u[rf(i + 1, j)]!); uz[c] = 0.5 * (fr.w[zf(i, j)]! + fr.w[zf(i, j + 1)]!);
      D[a] = Dmol + fr.nut[c]! / o.Sct;
    }
  }
  const speed = new Float64Array(nr * nz).fill(NaN), dEff = new Float64Array(nr * nz).fill(NaN);
  for (let a = 0; a < nf; a++) { const c = cellJ[a]! * nr + cellI[a]!; speed[c] = Math.hypot(ur[c]!, uz[c]!); dEff[c] = D[a]!; }
  const qIn = inF.reduce((x, y) => x + y, 0);

  // ---- tritium: advection + diffusion + wall permeation (relinearised)
  const KH = arr(FLIBE_SOLUBILITY[o.solubility]!, o.T);           // atoms m^-3 Pa^-1
  const tankWall = geom.p.tank_cm / 100;
  const perm = arr(INCONEL_PERMEABILITY[o.permeability]!, o.T) / tankWall; // atoms m^-2 s^-1 Pa^-0.5
  let c: Float64Array = new Float64Array(nf);
  // the channel's tritium: with the inflow (its exhaust is the tank's inflow) or straight to the outlet
  const rhsS = S.slice();
  if (channelIn) for (let a = 0; a < nf; a++) rhsS[a] += channelPerS * inF[a]! / qIn;
  const total = S.reduce((x, y) => x + y, 0) + channelPerS;
  // permeated flux (HTM permeabilities count H atoms) J = perm sqrt(p), p = c / K_H; linearise J ~ alpha c
  const alphaOf = (ca: number) => perm / Math.sqrt(KH * Math.max(ca, 1e3));
  let alpha = new Float64Array(nf).fill(0);
  // relinearise until the Sieverts loss settles (6 steps at ARC's few-tenths-of-a-percent
  // permeation, more when it is large); the reported flux is the exact one at the final c
  let permPrev = -1;
  for (let it = 0; it < 30; it++) {
    const A = new SparseBuilder(nf);
    faces.forEach((f, qq) => {
      const Fab = F[qq]!, Gd = (2 * D[f.a]! * D[f.b]! / (D[f.a]! + D[f.b]!)) * (f.area / h);
      if (scheme === "upwind") {
        // a -> b flow carries c_a out of a into b
        if (Fab > 0) { A.add(f.a, f.a, Fab); A.add(f.b, f.a, -Fab); } else { A.add(f.b, f.b, -Fab); A.add(f.a, f.b, Fab); }
        A.add(f.a, f.a, Gd); A.add(f.b, f.b, Gd); A.add(f.a, f.b, -Gd); A.add(f.b, f.a, -Gd);
      } else {
        // Patankar hybrid: neighbour coefficient max(-F, D - F/2, 0); conservative (row sums = net outflow)
        const aB = Math.max(-Fab, Gd - Fab / 2, 0), aA = Math.max(Fab, Gd + Fab / 2, 0);
        A.add(f.a, f.a, aB + Fab); A.add(f.a, f.b, -aB);
        A.add(f.b, f.b, aA - Fab); A.add(f.b, f.a, -aA);
      }
    });
    for (let a = 0; a < nf; a++) {
      if (outF[a]! > 0) A.add(a, a, outF[a]!);
      if (wallArea[a]! > 0 && alpha[a]! > 0) A.add(a, a, wallArea[a]! * alpha[a]!);
    }
    c = solver.solve(A.toCSC(), rhsS, it > 0);
    const next = new Float64Array(nf);
    let pe = 0;
    for (let a = 0; a < nf; a++) {
      next[a] = wallArea[a]! > 0 ? alphaOf(c[a]!) : 0;
      if (wallArea[a]! > 0) pe += wallArea[a]! * perm * Math.sqrt(Math.max(c[a]!, 0) / KH);
    }
    alpha = next;
    if (it >= 5 && Math.abs(pe - permPrev) <= 1e-12 * total) break;
    permPrev = pe;
  }
  let out = channelIn ? 0 : channelPerS, permOut = 0, inv = 0, saltV = 0;
  for (let a = 0; a < nf; a++) {
    out += outF[a]! * c[a]!;
    // the exact Sieverts flux at the converged concentration
    if (wallArea[a]! > 0) permOut += wallArea[a]! * perm * Math.sqrt(Math.max(c[a]!, 0) / KH);
    inv += c[a]! * vol(a); saltV += vol(a);
  }
  // where the turbulence has collapsed (D below 1e-3 of the tank's median: dead-end gaps the
  // k-epsilon cannot sustain), the inventory rests on molecular diffusion and is an upper bound
  const Ds = Float64Array.from(D).sort();
  const dCut = 1e-3 * (Ds[nf >> 1] ?? 0);
  let stagnant = 0;
  for (let a = 0; a < nf; a++) if (D[a]! < dCut) stagnant += c[a]! * vol(a);
  const warnings: string[] = [];
  if (inv > 0 && stagnant / inv > 0.05) warnings.push(`${Math.round(100 * stagnant / inv)}% of the inventory sits in dead-end gaps where the turbulence model has collapsed; buoyancy (not modelled) would stir them, so the inventory is an upper bound`);
  if (unresolved > 0.002 * saltV) warnings.push(`${unresolved.toFixed(1)} m3 of salt in gaps under two cells wide is not resolved by the flow (its tritium is counted in the nearest resolved salt)`);
  if (flowInfo && !flowInfo.converged) warnings.push(`the tank flow did not converge in ${flowInfo.iterations} steps`);
  const field = new Float64Array(nr * nz).fill(NaN);
  for (let a = 0; a < nf; a++) field[cellJ[a]! * nr + cellI[a]!] = c[a]!;
  const toMg = (atoms: number) => (atoms / NA) * T_G_PER_MOL * 1e3;
  return {
    grid: { r0, z0, h: hc, nr, nz }, c: field, speed, dEff, ur, uz,
    bredPerS: bred, channelPerS, outletPerS: out, permeationPerS: permOut,
    inventoryMg: toMg(inv), outletMgPerM3: toMg(out / o.flow),
    balance: (total - out - permOut) / total, saltM3: saltV, unresolvedM3: unresolved,
    stagnantFraction: inv > 0 ? stagnant / inv : 0, warnings,
    turnoverS: saltV / o.flow, meanStayS: inv / total,
    flowModel: o.flowModel, layout: tankLayout, flowInfo,
    seconds: (performance.now() - t0) / 1000,
  };
}

/** The tank's openings on the RANS grid (m): see TritiumOptions.layout. */
export function tankOpenings(geom: BlanketGeometry, g: AxiGrid, o: Pick<TritiumOptions, "flow" | "jetDeg" | "jetWidth" | "outletWidth" | "outletR"> & { layout: TankLayout }): Opening[] {
  const { nr, nz, h, fluid } = g;
  const F = (i: number, j: number) => i >= 0 && j >= 0 && i < nr && j < nz && fluid[j * nr + i] === 1;
  const zA = (i: number) => 2 * Math.PI * (g.r0 + (i + 0.5) * h) * h;
  const ops: Opening[] = [];
  if (o.layout === "distributed") {
    let A = 0;
    for (let i = 0; i < nr; i++) if (F(i, 0)) A += zA(i);
    for (let i = 0; i < nr; i++) if (F(i, 0)) ops.push({ dir: "z", i, j: 0, v: o.flow / A });
    for (let i = 0; i < nr; i++) if (F(i, nz - 1)) ops.push({ dir: "z", i, j: nz, v: 1 });
    return balanceOpenings(g, ops);
  }
  // interconnect: a downward slot in the VV's underside (z-faces with the VV above and salt
  // below) nearest the angle, as wide as jetWidth; the jet issues straight down whatever the
  // grid (a face-normal jet on a staircase would turn with the resolution)
  const R0 = geom.p.R0 / 100, th0 = (o.jetDeg * Math.PI) / 180;
  const cand: { op: Opening; d: number; area: number }[] = [];
  const angDist = (R: number, Z: number) => { const t = Math.atan2(Z, R - R0); return Math.abs(Math.atan2(Math.sin(t - th0), Math.cos(t - th0))); };
  for (let j = 1; j < nz; j++) for (let i = 0; i < nr; i++) {
    if (!(F(i, j - 1) && !F(i, j))) continue;
    cand.push({ op: { dir: "z", i, j, v: 0 }, d: angDist(g.r0 + (i + 0.5) * h, g.z0 + j * h), area: zA(i) });
  }
  cand.sort((x, y) => x.d - y.d);
  const jet = cand.slice(0, Math.max(1, Math.round(o.jetWidth / h)));
  const Aj = jet.reduce((s, x) => s + x.area, 0);
  for (const x of jet) ops.push({ ...x.op, v: -o.flow / Aj });
  const Rc = o.outletR ?? g.r0 + o.outletWidth / 2;
  for (let i = 0; i < nr; i++) {
    const R = g.r0 + (i + 0.5) * h;
    if (F(i, nz - 1) && Math.abs(R - Rc) <= o.outletWidth / 2 + 1e-9) ops.push({ dir: "z", i, j: nz, v: 1 });
  }
  if (ops.length === jet.length) throw new Error("tankOpenings: no roof outlet cells");
  return balanceOpenings(g, ops);
}

/** LIBRA's 0-D release model (libra_toolbox.tritium.model.Model): V dc/dt = S(t) -
 * (A_top k_top + A_wall k_wall) c, released tritium in Bq. Piecewise exact. */
export function libraRelease(p: {
  radius_m: number; height_m: number; tbr: number; neutronRate: number; kTop: number; kWall: number;
  irradiations: [number, number][]; times: number[];
}): { releasedBq: number[]; producedBq: number } {
  const A_top = Math.PI * p.radius_m ** 2;
  const A_wall = 2 * Math.PI * (p.radius_m + 0.06 * 0.0254) * p.height_m + A_top;
  const V = A_top * p.height_m;
  const lam = (A_top * p.kTop + A_wall * p.kWall) / V; // 1/s
  const S = p.tbr * p.neutronRate / V;                  // atoms m^-3 s^-1 while on
  const BQ_PER_ATOM = 3.57e14 * (3.016 / NA);           // specific activity x mass per atom
  // integrate dc/dt = S on(t) - lam c exactly between breakpoints; released = produced - V c
  const bps = [...new Set([0, ...p.irradiations.flat(), ...p.times])].sort((x, y) => x - y);
  let cAt = 0, prodAt = 0, tPrev = 0;
  const atT = new Map<number, number>();
  const on = (t: number) => p.irradiations.some(([a, b]) => t >= a && t < b);
  for (const t of bps) {
    const dt = t - tPrev;
    if (dt > 0) {
      const s = on(tPrev + dt / 2) ? S : 0;
      const e = Math.exp(-lam * dt);
      cAt = cAt * e + (lam > 0 ? (s / lam) * (1 - e) : s * dt);
      prodAt += s * V * dt;
    }
    atT.set(t, (prodAt - cAt * V) * BQ_PER_ATOM);
    tPrev = t;
  }
  let produced = 0;
  for (const [a, b] of p.irradiations) produced += (b - a) * p.tbr * p.neutronRate;
  return { releasedBq: p.times.map((t) => atT.get(t)!), producedBq: produced * BQ_PER_ATOM };
}
