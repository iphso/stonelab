// Solver3D configuration: the JSON a run is launched with (Node runner or browser), with every
// default spelled out so a run's config.json is complete and reproducible.
//
// Units are SI throughout (m, s, m^2/s, kg/m^3). The tube axis is z; the box's cross-section is
// centred on the axis (x = y = 0 at the box centre) and z runs from 0 to nz*hz.

import type { SprayConfig } from "./parcels.js";
import type { MistConfig } from "./mist.js";
import type { FilmConfig } from "./film.js";
import type { BodyConfig } from "./bodies.js";

export interface TubeGeometry {
  /** Inner radius of the tube (m). The fluid is r < radius. */
  radius: number;
}

/** A solid coaxial disc (electrode) inside the tube: a cylinder of `radius`, `thickness`, centred
 * at `z`. Phase 3 (EHD); parsed now so the SDF and masks already carry it. */
export interface DiscGeometry {
  z: number;
  radius: number;
  thickness: number;
}

export interface GeometryConfig {
  tube: TubeGeometry;
  discs?: DiscGeometry[];
  /** A solid central rod of this radius (m) carrying the discs; 0 = none. */
  rodRadius?: number;
  /** Walls thinner than a cell (the 0.4-0.5 mm discs on a ~1 mm grid): a face node whose link between
   * its two cell centres crosses the solid is closed, and a link between two open nodes of a velocity
   * component that crosses the solid is cut (a wall for that node's stencils; geometry.MASK.CUT).
   * Without it a sub-cell disc can vanish from the mask, or leave the velocity coupled through it. */
  thinWalls?: boolean;
  /** Solid bodies of registered kinds (bodies.ts): flow obstacles (with thinWalls) and, under ehd with
   * bodyEmitters, the corona electrodes. */
  bodies?: BodyConfig[];
}

export type ScalarWall = { type: "dirichlet"; value: number } | { type: "neumann"; flux: number };

export interface ScalarConfig {
  name: string;
  /** Molecular diffusivity (m^2/s). */
  kappa: number;
  /** Turbulent Prandtl/Schmidt number (kappa_t = nu_t / prt). */
  prt?: number;
  wall: ScalarWall;
  /** Volumetric source: s0 + s1 * w (w = axial velocity at the cell centre). s1 = -dTm/dz gives
   * the periodic uniform-wall-heat-flux problem (Kasagi's "mixed" condition). */
  source?: [number, number];
  initial?: number;
  /** Boussinesq coefficient: body force -beta * (s - ref) * g on the gas. 0 = passive. */
  buoyancyBeta?: number;
  buoyancyRef?: number;
}

/** Corona EHD (ions.ts): every disc at `voltage` against the grounded tube, the sub-grid
 * Kaptsov disc edge, the ions drifting in the gas velocity and their Coulomb force on the gas. The
 * ions are quasi-steady: `outerPerSolve` warm outer iterations every `solveEvery` steps. */
export interface EhdConfig {
  /** Disc potential (V); its sign is the ion polarity. */
  voltage: number;
  /** Ion mobility (m^2/V/s). */
  mobility: number;
  /** Corona onset field at the disc edge (V/m, Peek). */
  onsetField: number;
  /** The resolved (axisymmetric) edge's Laplace apex field per volt (1/m), the sub-grid calibration. */
  laplaceEdgeField: number;
  segments?: number;
  diffusivity?: number;
  gainMax?: number;
  solveEvery?: number;
  outerPerSolve?: number;
  /** Transport sweeps per outer iteration (default 1.5 (R - rd) / h). */
  sweeps?: number;
  poissonIters?: number;
  /** The initial (zero-flow, cold) solve: tolerance and the outer-iteration cap. */
  initTol?: number;
  initMaxOuter?: number;
  /** Emitters on geometry.bodies (their kinds' `emitter`, bodies.ts) instead of the disc edges: the kinds'
   * options (passed through), plus relax / stepClip / gainMax for the ion iteration. */
  bodyEmitters?: (Record<string, unknown> & { relax?: number; stepClip?: number; gainMax?: number }) | null;
}

export interface Solver3DConfig {
  /** Free-form label, copied to the outputs. */
  name?: string;
  grid: {
    nx: number;
    ny: number;
    nz: number;
    /** Cross-section spacing (m), x and y. */
    h: number;
    /** Axial spacing (m). */
    hz: number;
    /** Periodic along z; false = an inflow face at z = 0 and an outlet at the top (the last layer,
     * k = nz - 1, is the outlet's ghost layer: the tube is (nz - 1) hz long). */
    periodicZ?: boolean;
  };
  geometry: GeometryConfig;
  fluid: { nu: number; rho?: number };
  /** Body force per unit mass (m/s^2): a mean pressure gradient -dP/dz / rho in z drives a periodic
   * pipe (constant pressure gradient). `bulk`: constant flow rate instead (a periodic straight tube):
   * after every step w is shifted to keep the mean over the fluid w nodes at `bulk`. */
  forcing?: { fx?: number; fy?: number; fz?: number; bulk?: number | null };
  /** Open z: the inflow. "plug" / "poiseuille" / "power" (1/7th law) profiles of bulk `bulk`, or
   * "precursor": a periodic copy of the cross-section (`precursorLength` long, constant flow rate)
   * stepped alongside, its plane copied into the inflow every step (developed turbulent inflow). */
  inflow?: { profile?: "plug" | "poiseuille" | "power" | "precursor"; bulk: number; scalars?: number[]; precursorLength?: number };
  /** Open z: the convective outflow speed (default: the inflow bulk). */
  outflow?: { speed?: number };
  gravity?: [number, number, number];
  /** SGS model: "wale" (C_w, default 0.325) or "vreman" (cw = C_s, default 0.17). */
  sgs?: { model?: "wale" | "vreman" | "none"; cw?: number };
  /** Wall-modelled LES: "equilibrium" = Reichardt's law at a matching point `matchCells` cross-section
   * cells from the wall along its normal (Kawai & Larsson 2012: 2-3 cells avoids the log-layer
   * mismatch); the modelled stress replaces the no-slip gradient and the SGS flux at wall faces. */
  wallModel?: { type?: "none" | "equilibrium"; matchCells?: number };
  scalars?: ScalarConfig[];
  init?: {
    type?: "zero" | "poiseuille" | "turbulent" | "swirl";
    /** Bulk velocity of the initial profile ("turbulent": a 1/7th power law). */
    bulk?: number;
    /** Perturbation amplitude as a fraction of `bulk` ("turbulent"), or swirl amplitude (m/s). */
    amplitude?: number;
    seed?: number;
  };
  time: {
    /** End time (s). */
    tEnd: number;
    /** Fixed time step; omitted = from `cfl` and the viscous limit, re-evaluated at diagnostics. */
    dt?: number;
    cfl?: number;
    /** Statistics accumulate from this time on (s). */
    statsStart?: number;
    /** Steps between statistics samples. */
    statsEvery?: number;
    /** Steps between diagnostics readbacks (bulk velocity, CFL, divergence). */
    diagEvery?: number;
    /** Steps encoded per submit. */
    stepsPerSubmit?: number;
    /** Wall-clock cap (s); the run stops cleanly when exceeded. */
    wallLimit?: number;
  };
  /** semiCoarsenZ: once z can no longer halve (a wrapped z must keep an even period), keep halving x and y
   * alone instead of stopping the hierarchy (a grid like 320 x 320 x 48 otherwise stops at 40 x 40 x 6,
   * whose single-workgroup coarse solve dominates the step). */
  poisson?: { tol?: number; maxIter?: number; preSmooth?: number; coarsestSweeps?: number; semiCoarsenZ?: boolean };
  /** Immersed-wall distance (fraction of a cell) below which a node is a direct-forcing node (its value
   * interpolated between the wall and the opposite neighbour) rather than a Shortley-Weller node: keeps the
   * explicit viscous step bounded (dt ~ thetaMin) without moving the wall. */
  thetaMin?: number;
  /** Accumulate the wall's force on the gas (diagnostic; atomics on one address: slow). */
  diagWallForce?: boolean;
  /** Lagrangian spray parcels (parcels.ts), two-way coupled. */
  spray?: SprayConfig | null;
  /** Eulerian mist sections (mist.ts). */
  mist?: MistConfig | null;
  /** The 2D wall film (film.ts) on the tube wall; slotT / slotW: the gas scalars it exchanges with. */
  film?: (FilmConfig & { slotT: number; slotW: number }) | null;
  /** Corona EHD on the discs (ions.ts). */
  ehd?: EhdConfig | null;
  output?: {
    /** Write the instantaneous 3D fields at the end. */
    fields?: boolean;
    /** Accumulate time-averaged 3D fields (velocity, scalars) over the statistics window (mean/*). */
    mean3d?: boolean;
    /** With mean3d: also the second moments at cell centres, (u s0, v s0, w s0, nu_t) and (uu, vv, ww, s0^2)
     * (mean/us0, vs0, ws0, nut, uu_, vv_, ww_, s0s0): the resolved scalar flux and Reynolds stresses. */
    meanFlux?: boolean;
  };
}

export type ResolvedConfig = {
  name: string;
  gravity: [number, number, number];
  thetaMin: number;
  diagWallForce: boolean;
  grid: Required<Solver3DConfig["grid"]>;
  geometry: Required<GeometryConfig>;
  fluid: Required<Solver3DConfig["fluid"]>;
  forcing: Required<NonNullable<Solver3DConfig["forcing"]>>;
  inflow: Required<NonNullable<Solver3DConfig["inflow"]>> | null;
  outflow: { speed: number };
  sgs: Required<NonNullable<Solver3DConfig["sgs"]>>;
  wallModel: Required<NonNullable<Solver3DConfig["wallModel"]>>;
  scalars: Required<ScalarConfig>[];
  init: Required<NonNullable<Solver3DConfig["init"]>>;
  time: Required<Omit<Solver3DConfig["time"], "dt">> & { dt: number | null };
  poisson: Required<NonNullable<Solver3DConfig["poisson"]>>;
  output: Required<NonNullable<Solver3DConfig["output"]>>;
  spray: SprayConfig | null;
  mist: MistConfig | null;
  film: (FilmConfig & { slotT: number; slotW: number }) | null;
  ehd: EhdConfig | null;
};

export const MAX_SCALARS = 4;

export function resolveConfig(c: Solver3DConfig): ResolvedConfig {
  const scalars = (c.scalars ?? []).map((s) => ({
    name: s.name,
    kappa: s.kappa,
    prt: s.prt ?? 0.85,
    wall: s.wall,
    source: s.source ?? [0, 0],
    initial: s.initial ?? 0,
    buoyancyBeta: s.buoyancyBeta ?? 0,
    buoyancyRef: s.buoyancyRef ?? 0,
  })) as Required<ScalarConfig>[];
  if (scalars.length > MAX_SCALARS) throw new Error(`Solver3D: at most ${MAX_SCALARS} scalars`);
  const r: ResolvedConfig = {
    name: c.name ?? "solver3d",
    grid: { periodicZ: true, ...c.grid },
    geometry: { discs: [], rodRadius: 0, thinWalls: false, bodies: [], ...c.geometry },
    fluid: { rho: 1.2, ...c.fluid },
    forcing: { fx: 0, fy: 0, fz: 0, bulk: null, ...c.forcing },
    inflow: c.inflow ? { profile: "power", scalars: [], precursorLength: 6 * c.geometry.tube.radius, ...c.inflow } : null,
    outflow: { speed: c.outflow?.speed ?? c.inflow?.bulk ?? 0 },
    gravity: c.gravity ?? [0, 0, 0],
    sgs: { model: "wale", ...c.sgs, cw: c.sgs?.cw ?? (c.sgs?.model === "vreman" ? 0.17 : 0.325) },
    wallModel: { type: "none", matchCells: 2.5, ...c.wallModel },
    scalars,
    init: { type: "zero", bulk: 0, amplitude: 0, seed: 1, ...c.init },
    time: {
      cfl: 0.8,
      statsStart: Infinity,
      statsEvery: 10,
      diagEvery: 100,
      stepsPerSubmit: 10,
      wallLimit: Infinity,
      ...c.time,
      dt: c.time.dt ?? null,
    },
    poisson: { tol: 1e-5, maxIter: 40, preSmooth: 1, coarsestSweeps: 16, semiCoarsenZ: false, ...c.poisson },
    thetaMin: c.thetaMin ?? 0.25,
    diagWallForce: c.diagWallForce ?? false,
    output: { fields: true, mean3d: false, meanFlux: false, ...c.output },
    spray: c.spray ?? null,
    mist: c.mist ?? null,
    film: c.film ?? null,
    ehd: c.ehd ?? null,
  };
  if (!r.grid.periodicZ && !r.inflow) throw new Error("Solver3D: an open z (periodicZ false) needs an inflow");
  for (const [k, v] of Object.entries({ nx: r.grid.nx, ny: r.grid.ny, nz: r.grid.nz })) {
    if (!Number.isInteger(v) || v < 4 || v % 2) throw new Error(`Solver3D: grid.${k} must be an even integer >= 4 (got ${v})`);
  }
  const lx = r.grid.nx * r.grid.h;
  const ly = r.grid.ny * r.grid.h;
  if (r.geometry.tube.radius > 0.5 * Math.min(lx, ly) - r.grid.h) {
    throw new Error("Solver3D: the tube must sit at least one cell inside the box (the box edges are solid)");
  }
  return r;
}
