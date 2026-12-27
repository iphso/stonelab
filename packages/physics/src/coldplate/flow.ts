// Steady incompressible laminar flow on a Grid3 with solid cells (f64 CPU reference): staggered (MAC)
// velocities on faces, pressure in fluid cells, SIMPLEC pressure-velocity coupling.
//
// Why staggered on a fin-aligned grid: every wall of a box geometry is a cell face, so the normal
// velocity there is exactly zero and the no-slip shear uses the true half-cell wall distance -- the
// walls are body-fitted, with no immersed-boundary interpolation. Face velocities are also exactly
// the mass fluxes the energy equation needs, so the coupled heat transfer conserves to round-off.
//
// Discretisation: finite volume on the staggered control volumes. Convection is upwind in the
// matrix with a deferred correction to a second-order face value: van Leer-limited (default) or
// central. Central converged on the ducts (cell Re ~10) but limit-cycled at Re 890 in the Qu &
// Mudawar channel, where long streamwise cells give cell Re ~1000; the limited form converged. Diffusion is second order with the true
// distances on stretched grids. The pressure correction is the conduction operator's shape (one
// conductance per face, Dirichlet at pressure outlets), so it is solved by the same multigrid PCG.
//
// Boundaries (patches on domain sides; unlisted faces are no-slip walls):
//   wall      no slip, optional tangential velocity (moving lid);
//   inlet     prescribed normal velocity into the domain (constant or a function of position);
//   outlet    prescribed static pressure at the face; the face velocity is solved on a half control
//             volume with zero streamwise gradient;
//   symmetry  zero normal velocity, zero shear (also the way to make a 2-D case with nz = 1).
// Periodic axes (FlowProblem.periodic, OpenFOAM's cyclic): the two sides of an axis are one face, so a
// unit cell of a repeating geometry (a pin array, a channel pitch) stands for the whole array;
// FlowProblem.drive holds the mass flow through it with a uniform body force (meanVelocityForce).

import { applyOperator, type FaceOperator } from "./conduction.js";
import { Grid3 } from "./grid.js";
import { buildMg, strengthSemi } from "../stencil/mg.js";
import { pcg, type SolveResult } from "../stencil/krylov.js";
import { buildAmg, fcg } from "../stencil/amg.js";
import { applyFaces } from "../stencil/faces.js";

/**
 * The pressure-correction solve: flexible CG with an aggregation-AMG K-cycle (stencil/amg.ts), which
 * on a cold plate needs ~5x less time than geometric MG-PCG (37 vs 153 iterations on the demo plate:
 * pairwise geometric coarsening merges cells across fins). Falls back to MG-PCG if it does not reach
 * the tolerance.
 */
export function solvePressure(op: FaceOperator, rhs: Float64Array, x: Float64Array, tol: number, maxIter = 500): SolveResult {
  const amg = buildAmg(op);
  const r = fcg(op, (u, v) => applyFaces(op, u, v), rhs, x, { tol, maxIter: 200, precond: amg.precond });
  if (r.converged) return r;
  if (op.periodic) {
    // Geometric MG does not know the wrap links: continue the AMG-FCG solve instead.
    const r2 = fcg(op, (u, v) => applyFaces(op, u, v), rhs, x, { tol, maxIter, precond: amg.precond });
    return { ...r2, iterations: r.iterations + r2.iterations };
  }
  const mg = buildMg(op, { coarse: "series", semi: strengthSemi(0.25) });
  const r2 = pcg(op, rhs, x, { tol, precond: mg.precond, maxIter });
  return { ...r2, iterations: r.iterations + r2.iterations };
}

export type FlowSide = "x-" | "x+" | "y-" | "y+" | "z-" | "z+";
type Fn = number | ((x: number, y: number, z: number) => number);

export type FlowPatch = {
  name: string;
  side: FlowSide;
  rect?: readonly [number, number, number, number];
} & (
  | { kind: "wall"; velocity?: readonly [number, number, number] }
  | { kind: "inlet"; velocity: Fn }
  /** Fixed static pressure p where the flow leaves. `totalPressure`: an opening (OpenFOAM's
   *  totalPressure), where fluid entering through the patch arrives at static p - rho u_n^2 / 2 (total
   *  pressure p), so entrainment through a free boundary (a jet's surroundings) stays bounded. */
  | { kind: "outlet"; p?: number; totalPressure?: boolean }
  | { kind: "symmetry" }
);

/** Momentum convection scheme -> FlowSolver.momentum's flag: van Leer TVD (true), central (false), or
 *  linear upwind ("lu": phi_U + (phi_D - phi_UU) / 4, unlimited, OpenFOAM's linearUpwind). The TVD
 *  limiter clips to first-order upwind wherever a Cartesian velocity component has an extremum, which
 *  in a turning flow is everywhere: the exact free vortex lost power through it at a rate that does not
 *  fall with the grid next to cut walls, and the turbulent 90-degree bend (rung 21) lost twice
 *  OpenFOAM's total pressure through the turn, and a laminar channel at 45 degrees to the grid had
 *  2.7x its friction (linear upwind +17%). The default is linear upwind (2026-12-12). */
export const schemeFlag = (s: "vanleer" | "central" | "linearUpwind" | undefined): boolean | "lu" => ((s ?? "linearUpwind") === "linearUpwind" ? "lu" : s === "vanleer");

export interface FlowProblem {
  grid: Grid3;
  /** 1 for fluid cells. */
  fluid: Uint8Array;
  rho: number;
  /** Dynamic viscosity: constant, or per cell (fluid cells), Pa s. */
  mu: number | Float64Array;
  boundaries: readonly FlowPatch[];
  /** Cut-cell walls: per cell and direction (index 6 c + 2 axis + (1 if +)), the distance from a
   *  fluid cell's centre to the wall along that axis, m, where the neighbour that way is solid; 0 =
   *  the wall is on the cell face. Wall shear on the velocity nodes beside it then sees the true wall
   *  distance (Shortley-Weller), so curved and oblique walls are second order instead of stair-stepped.
   *  The cell's fluid/solid state still decides which velocity faces are open. */
  wallDist?: Float32Array;
  /** Cut cells (geometry.ts cutCellApertures): the open fraction of every velocity face, per component
   *  (face layout as FlowSolver.vel). Mass fluxes, the pressure force on a face and the diffusion
   *  through partly blocked control-volume faces scale with it, and the blocked part of a
   *  control-volume face is a wall at the distance from the open part's centre (A h / 2 for a node of
   *  open fraction A), so curved walls are seen through partial areas instead of whole blocked cells
   *  (FAVOR). `fluid` must then be the flow cells cutCellApertures returns; `wallDist` is not used. */
  apert?: readonly [Float32Array, Float32Array, Float32Array];
  /** With `apert`: the fluid volume fraction per cell (the SST's wall distance in cut cells). */
  vfrac?: Float32Array;
  /** Periodic axes (cyclic pairs of domain sides, OpenFOAM's `cyclic`): the face at index 0 along such
   *  an axis is also the face at index n; cells n - 1 and 0 are neighbours through it. The geometry
   *  (fluid mask, apertures, spacing at the two ends) must itself be periodic; no patches on those
   *  sides. */
  periodic?: readonly [boolean, boolean, boolean];
  /** Streamwise-periodic driving (OpenFOAM's meanVelocityForce): a uniform body force along `axis` (a
   *  periodic axis), adjusted every outer iteration so the mass flow through the periodic plane is
   *  `massFlow`, kg/s. The solved p is then the periodic part; the mean gradient is -FlowSolver.gradP. */
  drive?: { axis: 0 | 1 | 2; massFlow: number };
  /** Porous zones (OpenFOAM's DarcyForchheimer explicitPorositySource): zone index per cell (0 none,
   *  z -> zones[z - 1]); each zone has Darcy coefficients d (1/m^2) and Forchheimer coefficients f
   *  (1/m) per axis. The momentum equation of a face gains the sink (mu d + rho |U| f / 2) u per unit
   *  volume over its control volume (each adjacent cell's half), implicitly; velocities are superficial
   *  and the full viscous term stays (Darcy-Brinkman-Forchheimer with mu_eff = mu). Porous cells must be
   *  flow cells (`fluid`); their conduction material carries the effective conductivity. */
  porous?: { zone: Uint8Array; zones: readonly { d: readonly [number, number, number]; f: readonly [number, number, number] }[] };
}


export interface FlowOptions {
  /** Momentum under-relaxation (SIMPLEC tolerates 0.7-0.9). */
  alphaU?: number;
  /** Pressure relaxation (1 for SIMPLEC). */
  alphaP?: number;
  /** Weight of the deferred correction: 1 full second order, 0 upwind. */
  central?: number;
  /** Second-order face value of the deferred correction (default "linearUpwind"). */
  scheme?: "vanleer" | "central" | "linearUpwind";
  /** Gauss-Seidel sweeps per momentum solve. */
  momentumSweeps?: number;
  /** Pressure-correction PCG tolerance (relative to the mass imbalance; SIMPLEC needs only a rough
   *  solve per outer iteration: 1e-2 and 1e-6 give the same converged field, 1e-2 is faster). */
  pTol?: number;
  maxOuter?: number;
  /** Stop when the scaled mass and momentum residuals are both below this. */
  tol?: number;
  log?: (s: string) => void;
}

/** Face status per velocity component. */
const ACTIVE = 0, FIXED = 1, OUTLET = 2;

export interface FlowState {
  u: Float64Array;
  v: Float64Array;
  w: Float64Array;
  p: Float64Array;
}

export interface FlowResult {
  outer: number;
  converged: boolean;
  /** Per outer iteration: [mass residual, momentum residual] (scaled). */
  history: [number, number][];
}

export class FlowSolver {
  readonly prob: FlowProblem;
  readonly g: Grid3;
  /** Face dims per component. */
  readonly fd: [number, number, number][];
  readonly status: Int8Array[];
  readonly fixed: Float64Array[];
  readonly vel: Float64Array[];
  readonly p: Float64Array;
  /** SIMPLEC d = A / (a_P - sum a_nb) per face (0 for non-active faces). */
  readonly dcoef: Float64Array[];
  /** Outlet pressure per face of each component (NaN elsewhere). */
  readonly pOut: Float64Array[];
  /** 1 on outlet faces of a `totalPressure` patch. */
  readonly pTotal: Uint8Array[];
  /** Per-cell viscosity. */
  readonly mu: Float64Array;
  /** Per-cell viscosity for the shear on a wall face of that cell (a wall function's effective
   *  viscosity, tau_w = muWall u / (d/2)); NaN = use `mu`. */
  readonly muWall: Float64Array;
  /** Convection reads a cut-wall-closed face's velocity as its open neighbours' (momentum's uConv);
   *  false: the wall's 0 (the discretisation before 2026-12-16, for comparison). */
  closedFaceConvection = true;
  /** Per side (6): tangential code per boundary cell, 0 wall, 1 symmetry, 2 inlet, 3 outlet. */
  readonly sym: Uint8Array[] = [];
  /** Periodic axes. */
  readonly per: [boolean, boolean, boolean];
  /** Streamwise-periodic driving force per unit volume along prob.drive.axis, Pa/m (= -mean dp/dx). */
  gradP = 0;
  /** Explicit body force per unit volume on each velocity component's faces, N/m^3 (e.g. the
   *  divergence of a non-linear turbulent stress, SstModel's QCR), or null. */
  bodyForce: [Float64Array, Float64Array, Float64Array] | null = null;
  /** Porous zones per cell (prob.porous): Darcy d and Forchheimer f per axis, 3 per cell; null without. */
  readonly porD: Float64Array | null = null;
  readonly porF: Float64Array | null = null;

  constructor(prob: FlowProblem) {
    this.prob = prob;
    const g = (this.g = prob.grid);
    const { nx, ny, nz } = g;
    this.fd = [[nx + 1, ny, nz], [nx, ny + 1, nz], [nx, ny, nz + 1]];
    this.status = this.fd.map((d) => new Int8Array(d[0] * d[1] * d[2]));
    this.fixed = this.fd.map((d) => new Float64Array(d[0] * d[1] * d[2]));
    this.vel = this.fd.map((d) => new Float64Array(d[0] * d[1] * d[2]));
    this.dcoef = this.fd.map((d) => new Float64Array(d[0] * d[1] * d[2]));
    this.pOut = this.fd.map((d) => new Float64Array(d[0] * d[1] * d[2]).fill(NaN));
    this.pTotal = this.fd.map((d) => new Uint8Array(d[0] * d[1] * d[2]));
    this.p = new Float64Array(g.n);
    this.mu = typeof prob.mu === "number" ? new Float64Array(g.n).fill(prob.mu) : prob.mu;
    this.muWall = new Float64Array(g.n).fill(NaN);
    this.per = [!!prob.periodic?.[0], !!prob.periodic?.[1], !!prob.periodic?.[2]];
    for (let a = 0; a < 3; a++) {
      if (!this.per[a]) continue;
      if ([nx, ny, nz][a]! < 2) throw new Error("FlowSolver: a periodic axis needs at least 2 cells");
      if (prob.boundaries.some((b) => b.side[0] === "xyz"[a])) throw new Error(`FlowSolver: patches on periodic sides ${"xyz"[a]}`);
    }
    if (prob.drive && !this.per[prob.drive.axis]) throw new Error("FlowSolver: drive axis must be periodic");
    if (prob.porous) {
      const { zone, zones } = prob.porous;
      this.porD = new Float64Array(3 * g.n);
      this.porF = new Float64Array(3 * g.n);
      for (let c = 0; c < g.n; c++) {
        const z = zone[c]!;
        if (!z) continue;
        const Z = zones[z - 1];
        if (!Z) throw new Error(`FlowSolver: porous zone ${z} undefined`);
        if (!prob.fluid[c]) throw new Error("FlowSolver: porous cells must be flow cells");
        for (let a = 0; a < 3; a++) { this.porD[3 * c + a] = Z.d[a]!; this.porF[3 * c + a] = Z.f[a]!; }
      }
    }
    // Side tangential-condition maps: for each side, per boundary-face (2-D index on the side) a code:
    // 0 wall, 1 symmetry, 2 inlet (tangential 0, like a wall), 3 outlet (zero gradient).
    this.classify();
    // Fluid bounding box: the pressure correction lives on fluid cells only, so it is solved on this
    // sub-grid (solid cells outside it would be decoupled identity rows).
    const { nx: X, ny: Y, nz: Z } = g;
    const lo = [X, Y, Z], hi = [-1, -1, -1];
    for (let k = 0; k < Z; k++)
      for (let j = 0; j < Y; j++)
        for (let i = 0; i < X; i++)
          if (prob.fluid[g.idx(i, j, k)]) {
            const c = [i, j, k];
            for (let a = 0; a < 3; a++) { lo[a] = Math.min(lo[a]!, c[a]!); hi[a] = Math.max(hi[a]!, c[a]!); }
          }
    if (hi[0]! < 0) throw new Error("FlowSolver: no fluid cells");
    // The wrap links of a periodic axis join its two ends, so the pressure box spans it.
    for (let a = 0; a < 3; a++) if (this.per[a]) { lo[a] = 0; hi[a] = [X, Y, Z][a]! - 1; }
    this.box = [lo[0]!, hi[0]! + 1, lo[1]!, hi[1]! + 1, lo[2]!, hi[2]! + 1];
    this.pGrid = new Grid3(g.xf.slice(lo[0]!, hi[0]! + 2), g.yf.slice(lo[1]!, hi[1]! + 2), g.zf.slice(lo[2]!, hi[2]! + 2));
  }

  /** Fluid bounding box [i0, i1, j0, j1, k0, k1) and its grid (the pressure-correction domain). */
  readonly box: [number, number, number, number, number, number];
  readonly pGrid: Grid3;
  get hasOutlet(): boolean {
    return this.status.some((st) => st.includes(OUTLET));
  }

  /** Per side (6): wall velocity (3 per boundary cell). */
  readonly wallVel: Float64Array[] = [];

  /** Side index 0..5 for x-, x+, y-, y+, z-, z+. */
  private sideDims(s: number): [number, number] {
    const a = s >> 1;
    const { nx, ny, nz } = this.g;
    return a === 0 ? [ny, nz] : a === 1 ? [nx, nz] : [nx, ny];
  }

  private classify(): void {
    const g = this.g;
    const { nx, ny, nz } = g;
    const fl = this.prob.fluid;
    const N = [nx, ny, nz];
    const C = [g.xc, g.yc, g.zc];
    const F = [g.xf, g.yf, g.zf];
    // Interior faces: active if both cells fluid, else fixed at 0.
    for (let a = 0; a < 3; a++) {
      const [d0, d1, d2] = this.fd[a]!;
      const st = this.status[a]!;
      for (let k = 0; k < d2; k++)
        for (let j = 0; j < d1; j++)
          for (let i = 0; i < d0; i++) {
            const f = i + d0 * (j + d1 * k);
            const t = [i, j, k][a]!;
            // Periodic axis: face n is a copy of face 0 (kept FIXED, synced), face 0 is interior.
            if ((t === 0 && !this.per[a]) || t === N[a]) {
              st[f] = FIXED; // boundary: set below
              continue;
            }
            const lo = [i, j, k];
            lo[a] = t === 0 ? N[a]! - 1 : t - 1;
            const cL = g.idx(lo[0]!, lo[1]!, lo[2]!), cU = g.idx(i, j, k);
            st[f] = fl[cL] && fl[cU] && (!this.prob.apert || this.prob.apert[a][f]! > 0) ? ACTIVE : FIXED;
          }
    }
    // Side maps.
    const sides: FlowSide[] = ["x-", "x+", "y-", "y+", "z-", "z+"];
    for (let s = 0; s < 6; s++) {
      const [na, nb] = this.sideDims(s);
      this.sym.push(new Uint8Array(na * nb));
      this.wallVel.push(new Float64Array(na * nb * 3));
    }
    for (let s = 0; s < 6; s++) {
      const a = s >> 1, hi = s & 1;
      if (this.per[a]) continue;
      const [b1, b2] = a === 0 ? [1, 2] : a === 1 ? [0, 2] : [0, 1];
      const [na, nb] = this.sideDims(s);
      const patches = this.prob.boundaries.filter((p) => p.side === sides[s]);
      for (let q = 0; q < nb; q++)
        for (let r = 0; r < na; r++) {
          const ijk = [0, 0, 0];
          ijk[a] = hi ? N[a]! - 1 : 0;
          ijk[b1] = r;
          ijk[b2] = q;
          const cell = g.idx(ijk[0]!, ijk[1]!, ijk[2]!);
          let pt: FlowPatch | undefined;
          for (const p of patches) {
            const rc = p.rect;
            const u1 = C[b1]![r]!, u2 = C[b2]![q]!;
            if (!rc || (u1 >= rc[0] && u1 <= rc[1] && u2 >= rc[2] && u2 <= rc[3])) pt = p;
          }
          const fIdx = [...ijk];
          fIdx[a] = hi ? N[a]! : 0;
          const [d0, d1] = this.fd[a]!;
          const f = fIdx[0]! + d0 * (fIdx[1]! + d1 * fIdx[2]!);
          const code = !pt || pt.kind === "wall" ? 0 : pt.kind === "symmetry" ? 1 : pt.kind === "inlet" ? 2 : 3;
          this.sym[s]![r + na * q] = code;
          if (pt?.kind === "wall" && pt.velocity) for (let c = 0; c < 3; c++) this.wallVel[s]![3 * (r + na * q) + c] = pt.velocity[c]!;
          if (!fl[cell]) continue;
          if (pt?.kind === "inlet") {
            const pos = [0, 0, 0];
            pos[a] = F[a]![hi ? N[a]! : 0]!;
            pos[b1] = C[b1]![r]!;
            pos[b2] = C[b2]![q]!;
            const vIn = typeof pt.velocity === "number" ? pt.velocity : pt.velocity(pos[0]!, pos[1]!, pos[2]!);
            this.fixed[a]![f] = hi ? -vIn : vIn;
          } else if (pt?.kind === "outlet") {
            this.status[a]![f] = OUTLET;
            this.pOut[a]![f] = pt.p ?? 0;
            if (pt.totalPressure) this.pTotal[a]![f] = 1;
          }
        }
    }
    for (let a = 0; a < 3; a++) {
      const st = this.status[a]!, fx = this.fixed[a]!, v = this.vel[a]!;
      for (let f = 0; f < st.length; f++) if (st[f] === FIXED) v[f] = fx[f]!;
    }
    this.syncPeriodic();
  }

  /** Copies face 0 to face n along each periodic axis (velocity component along that axis). */
  syncPeriodic(): void {
    const { nx, ny, nz } = this.g;
    for (let a = 0; a < 3; a++) {
      if (!this.per[a]) continue;
      const [d0, d1, d2] = this.fd[a]!;
      const u = this.vel[a]!;
      const N = [nx, ny, nz][a]!;
      const s = a === 0 ? 1 : a === 1 ? d0 : d0 * d1;
      for (let k = 0; k < (a === 2 ? 1 : d2); k++)
        for (let j = 0; j < (a === 1 ? 1 : d1); j++)
          for (let i = 0; i < (a === 0 ? 1 : d0); i++) {
            const f = i + d0 * (j + d1 * k);
            u[f + N * s] = u[f]!;
          }
    }
  }

  /** [residual, scale] of each component's last momentum assembly. */
  readonly lastMomentum: [number, number][] = [[0, 0], [0, 0], [0, 0]];

  private work: { aP: Float64Array; aN: Float64Array; bS: Float64Array; nb: Int32Array }[] = [];

  /** Assembles component a's momentum equations, sets its d coefficients, relaxes with `sweeps`
   *  Gauss-Seidel sweeps (0: assembly only); returns the scaled residual before the sweeps. */
  momentum(a: number, alpha: number, central: number, sweeps: number, limited: boolean | "lu"): number {
    // Allocation-free scalar assembly: one pass per face, geometry recomputed from the tensor grid and
    // the fluid mask (the same per-face function a GPU kernel evaluates).
    const g = this.g;
    const nx = g.nx, ny = g.ny;
    const N0 = g.nx, N1 = g.ny, N2 = g.nz;
    const Nax = (x: number) => (x === 0 ? N0 : x === 1 ? N1 : N2);
    const Cc = [g.xc, g.yc, g.zc] as const;
    const D = [g.dx, g.dy, g.dz] as const;
    const rho = this.prob.rho;
    const fl = this.prob.fluid;
    const mu = this.mu, muW = this.muWall;
    const apA = this.prob.apert;
    const wdist = apA ? undefined : this.prob.wallDist;
    const p = this.p;
    const apa = apA?.[a];
    const [d0, d1, d2] = this.fd[a]!;
    const st = this.status[a]!;
    const ua = this.vel[a]!;
    const nf = d0 * d1 * d2;
    if (!this.work[a]) this.work[a] = { aP: new Float64Array(nf), aN: new Float64Array(nf * 6), bS: new Float64Array(nf), nb: new Int32Array(nf * 6) };
    const { aP, aN, bS, nb } = this.work[a]!;
    aN.fill(0);
    const stride = [1, d0, d0 * d1];
    const per = this.per;
    const dd = [d0, d1, d2];
    /** Face of this component next to face ff along axis x (dir +-1), across a periodic wrap; -1 off the domain. */
    const nbOf = (ff: number, x: number, dir: number): number => {
      const co = x === 0 ? ff % d0 : x === 1 ? Math.floor(ff / d0) % d1 : Math.floor(ff / (d0 * d1));
      let c2 = co + dir;
      const n = per[x] && x === a ? Na : dd[x]!;
      if (per[x]) c2 = (c2 + n) % n;
      else if (c2 < 0 || c2 >= n) return -1;
      return ff + (c2 - co) * stride[x]!;
    };
    const wrapB = (t: number, n: number) => (t < 0 ? t + n : t >= n ? t - n : t);
    /** The velocity convection carries from face ff, read from a stencil along axis ax: its own, except
     *  on a face closed by a cut wall (apertures, fixed, open fraction 0). Fluid sliding past a stair of
     *  the cut wall trades momentum between the open faces on either side of the stair, not with the
     *  wall's 0: with 0, every stair took the streamwise momentum out of the fluid turning round it and
     *  the pressure put it back, a loss that did not fall with the grid (an inviscid bend lost 0.1 of a
     *  velocity head at 20 cells across). Seen across (ax != a), a closed face stands for its open
     *  neighbours along a (the face upstream of the stair); seen along a, for its open neighbours across
     *  (the faces the flow turns into) -- so the CVs on the two sides of a stair exchange the same mean
     *  value. Diffusion still sees the no-slip 0. */
    const closedConv = this.closedFaceConvection && !!apa;
    const uConv = (ff: number, ax: number): number => {
      if (!closedConv || st[ff] !== FIXED || apa![ff]! > 0) return ua[ff]!;
      let s = 0, m = 0;
      for (const x of ax === a ? [b1, b2] : [a])
        for (const dir of [-1, 1]) {
          const q = nbOf(ff, x, dir);
          if (q >= 0 && st[q] !== FIXED && apa![q]! > 0) { s += ua[q]!; m++; }
        }
      return m ? s / m : 0;
    };
    const drive = this.prob.drive && this.prob.drive.axis === a ? this.gradP : 0;
    const bf = this.bodyForce?.[a];
    // Porous resistance per unit volume of each cell for this component, mu d + rho |U| f / 2.
    const porD = this.porD, porF = this.porF;
    let porR: Float64Array | null = null;
    if (porD && porF) {
      porR = new Float64Array(g.n);
      const [U0, U1, U2] = this.vel as [Float64Array, Float64Array, Float64Array];
      const nz = g.nz;
      for (let k = 0; k < nz; k++)
        for (let j = 0; j < ny; j++)
          for (let i = 0; i < nx; i++) {
            const c = i + nx * (j + ny * k);
            if (!this.prob.porous!.zone[c]) continue;
            const uu = 0.5 * (U0[i + (nx + 1) * (j + ny * k)]! + U0[i + 1 + (nx + 1) * (j + ny * k)]!);
            const vv = 0.5 * (U1[i + nx * (j + (ny + 1) * k)]! + U1[i + nx * (j + 1 + (ny + 1) * k)]!);
            const ww = 0.5 * (U2[c]! + U2[c + nx * ny]!);
            porR[c] = mu[c]! * porD[3 * c + a]! + 0.5 * rho * porF[3 * c + a]! * Math.hypot(uu, vv, ww);
          }
    }
    const b1 = a === 0 ? 1 : 0, b2 = a === 2 ? 1 : 2;
    const Na = Nax(a);
    const Da = D[a];
    const pOut = this.pOut[a]!;
    const pTot = this.pTotal[a]!;
    // Cell index with coordinates (c0, c1, c2).
    const cell = (c0: number, c1: number, c2: number) => c0 + nx * (c1 + ny * c2);
    /** phi_face - phi_upwind for a CV face between faces f and nbF = f + dir * stride[axis]. */
    const dc = (f: number, nbF: number, dir: number, axis: number, Fo: number, linear: number): number => {
      const up = Fo >= 0 ? f : nbF, dn = Fo >= 0 ? nbF : f;
      if (!limited) return linear - uConv(up, axis);
      const step = Fo >= 0 ? -dir : dir;
      const far = nbOf(up, axis, step);
      // Linear upwind beside a closed face, far-upwind or downwind (its 0 is not this component's value
      // beyond a wall; as data in the upwind gradient it made each wall-adjacent node dissipate, the
      // free vortex's loss not falling with the grid): the central value. Off the domain (outlets,
      // inlets): upwind.
      if (limited === "lu" && far >= 0 && (st[far] === FIXED || st[dn] === FIXED)) return linear - uConv(up, axis);
      if (far < 0) return 0;
      const dTu = uConv(up, axis) - uConv(far, axis), dTd = uConv(dn, axis) - uConv(up, axis);
      if (limited === "lu") return 0.25 * (dTu + dTd); // linear upwind: phi_U + grad_U . d, central gradient
      return dTu * dTd > 0 ? (dTu * dTd) / (dTu + dTd) : 0;
    };
    const ijk = [0, 0, 0];

    for (let k = 0; k < d2; k++)
      for (let j = 0; j < d1; j++)
        for (let i = 0; i < d0; i++) {
          const f = i + d0 * (j + d1 * k);
          if (st[f] === FIXED) continue;
          ijk[0] = i; ijk[1] = j; ijk[2] = k;
          const t = ijk[a]!;
          const outlet = st[f] === OUTLET;
          const hasL = t > 0 || per[a], hasU = t < Na;
          const tL = t === 0 ? Na - 1 : t - 1; // the cell below (across the wrap on a periodic axis)
          // Cells below / above the face along a.
          let cellL = -1, cellU = -1;
          if (hasL) { ijk[a] = tL; cellL = cell(ijk[0]!, ijk[1]!, ijk[2]!); ijk[a] = t; }
          if (hasU) cellU = cell(i, j, k);
          const wL = hasL ? 0.5 * Da[tL]! : 0;
          const wU = hasU ? 0.5 * Da[t]! : 0;
          const ext = wL + wU;
          const w1 = D[b1][ijk[b1]!]!, w2 = D[b2][ijk[b2]!]!;
          const Aa = w1 * w2;
          let ap = 0, src = 0;
          const o6 = 6 * f;
          const muF = hasL && hasU ? 0.5 * (mu[cellL]! + mu[cellU]!) : mu[hasL ? cellL : cellU]!;
          const mw = (c: number) => (Number.isNaN(muW[c]!) ? mu[c]! : muW[c]!);
          const muFW = hasL && hasU ? 0.5 * (mw(cellL) + mw(cellU)) : mw(hasL ? cellL : cellU);

          // --- along a: CV faces at the centres of cells L and U. An outlet's missing half adds nothing
          // (zero streamwise gradient; a_P = sum a_nb, so the outflow does not enter a_P: adding F_out
          // double-counted the momentum flux, K_inf 2.75 vs 0.674 between plates).
          for (let side = 0; side < 2; side++) {
            if (side === 0 ? !hasL : !hasU) continue;
            const sg = side === 0 ? -1 : 1;
            const nbF = nbOf(f, a, sg);
            const cellC = side === 0 ? cellL : cellU;
            const uc = 0.5 * (ua[f]! + ua[nbF]!);
            // Cut cells: the mass flux through the CV face at C's centre from the two face fluxes, and
            // its open area as their mean open fraction.
            const Af = apa ? apa[f]! : 1, An = apa ? apa[nbF]! : 1;
            const Fo = rho * (apa ? 0.5 * (Af * ua[f]! + An * ua[nbF]!) : uc) * Aa * sg;
            let Dd = (mu[cellC]! * Aa * (apa ? 0.5 * (Af + An) : 1)) / Da[side === 0 ? tL : t]!;
            if (wdist && st[nbF] === FIXED) {
              // Cut-cell wall beyond cell C along a (0 where C has no solid neighbour that way).
              const w = wdist[6 * cellC + 2 * a + side]!;
              if (w > 0) Dd = (mu[cellC]! * Aa) / (0.5 * Da[side === 0 ? tL : t]! + w);
            }
            const coef = Dd + Math.max(-Fo, 0);
            ap += coef; // a_P = sum a_nb: the continuity term F_out - F_in is dropped (zero at convergence)
            if (st[nbF] === FIXED) src += closedConv ? Dd * ua[nbF]! + Math.max(-Fo, 0) * uConv(nbF, a) : coef * ua[nbF]!;
            else { aN[o6 + side] = coef; nb[o6 + side] = nbF; }
            src -= central * Fo * dc(f, nbF, sg, a, Fo, st[nbF] === FIXED ? 0.5 * (ua[f]! + uConv(nbF, a)) : uc);
            src -= sg * p[cellC]! * Aa * Af; // the CV face at the centre of cell C carries p_C (open part)
          }
          if (outlet) {
            let pb = pOut[f]!;
            // Inflow at total pressure: static p0 - rho u^2 / 2, implicit as rho |u_old| / 2 times u on the diagonal.
            if (pTot[f] && (hasL ? ua[f]! < 0 : ua[f]! > 0)) ap += 0.5 * rho * Math.abs(ua[f]!) * Aa;
            src += (hasL ? -1 : 1) * pb * Aa;
          }
          if (drive) src += drive * Aa * (apa ? apa[f]! : 1) * ext; // streamwise-periodic body force
          if (bf) src += bf[f]! * Aa * (apa ? apa[f]! : 1) * ext;
          if (porR) ap += Aa * (apa ? apa[f]! : 1) * ((hasL ? wL * porR[cellL]! : 0) + (hasU ? wU * porR[cellU]! : 0)); // porous sink

          // --- across: directions b1, b2.
          for (let bi = 0; bi < 2; bi++) {
            const b = bi === 0 ? b1 : b2;
            const wOther = bi === 0 ? w2 : w1;
            const Db = D[b];
            const Nb = Nax(b);
            const tb = ijk[b]!;
            const vb = this.vel[b]!;
            const e0 = this.fd[b]![0], e1 = this.fd[b]![1];
            const area = ext * wOther;
            // Cut cells: open fraction of the CV face at b-face index tE (the mean of the two b-faces it
            // halves; 1 on the box sides), and the shift of a node's open-part centre along b from its
            // face centre, (1 - A) h / 2 towards the more open side (exact for a wall parallel to b).
            const apbb = apA?.[b];
            const phiEdge = (tE: number): number => {
              if (!apbb) return 1;
              if (per[b]) tE = wrapB(tE, Nb);
              else if (tE <= 0 || tE >= Nb) return 1;
              const s0 = ijk[b]!;
              ijk[b] = tE;
              let o = 0;
              if (hasL) { ijk[a] = tL; o += apbb[ijk[0]! + e0 * (ijk[1]! + e1 * ijk[2]!)]! * wL; }
              if (hasU) { ijk[a] = t; o += apbb[ijk[0]! + e0 * (ijk[1]! + e1 * ijk[2]!)]! * wU; }
              ijk[a] = t; ijk[b] = s0;
              return o / ext;
            };
            const shift = (tN: number, A: number) => (apbb && A < 1 ? 0.5 * (1 - A) * Db[tN]! * (phiEdge(tN + 1) - phiEdge(tN)) : 0); // tN in range
            const sF = apa ? shift(tb, apa[f]!) : 0;
            for (let side = 0; side < 2; side++) {
              const sg = side === 0 ? -1 : 1;
              // Mass flux: velocity component b at b-face tb + side of cells L and U, weighted by halves.
              ijk[b] = tb + side;
              let mflux = 0, open = 0;
              const apb = apA?.[b];
              if (hasL) { ijk[a] = tL; const fb = ijk[0]! + e0 * (ijk[1]! + e1 * ijk[2]!); const o = apb ? apb[fb]! : 1; mflux += vb[fb]! * o * wL * wOther; open += o * wL; }
              if (hasU) { ijk[a] = t; const fb = ijk[0]! + e0 * (ijk[1]! + e1 * ijk[2]!); const o = apb ? apb[fb]! : 1; mflux += vb[fb]! * o * wU * wOther; open += o * wU; }
              ijk[a] = t; ijk[b] = tb;
              // Open fraction of this CV face (cut cells): the mean of the two b-faces it halves.
              const phi = apb ? open / ext : 1;
              const Fo = rho * mflux * sg;
              const inDomain = per[b] || (side === 0 ? tb > 0 : tb < Nb - 1);
              if (inDomain) {
                const nbF = nbOf(f, b, sg);
                const tbn = wrapB(tb + sg, Nb);
                const dist0 = per[b] ? 0.5 * (Db[tb]! + Db[tbn]!) : Math.abs(Cc[b][tb + sg]! - Cc[b][tb]!);
                const dist = apa ? Math.max(0.05 * dist0, Math.abs(sg * dist0 + shift(tbn, apa[nbF]!) - sF)) : dist0;
                // Neighbour row of cells across this b-face: both solid -> wall at the face.
                ijk[b] = tbn;
                let bothSolid = true, muS = 0, muN = 0;
                if (hasL) { ijk[a] = tL; const cn = cell(ijk[0]!, ijk[1]!, ijk[2]!); if (fl[cn]) { bothSolid = false; muS += mu[cn]!; muN++; } }
                if (hasU) { ijk[a] = t; const cn = cell(ijk[0]!, ijk[1]!, ijk[2]!); if (fl[cn]) { bothSolid = false; muS += mu[cn]!; muN++; } }
                ijk[a] = t; ijk[b] = tb;
                if (apb && !bothSolid && phi < 1) {
                  // Partly blocked CV face: the blocked part is a wall at the distance from the node's
                  // open part to it (A h / 2: exact for a wall parallel to the face cutting the node's
                  // face plane), the open part couples to the neighbour.
                  const Af = apa![f]!;
                  ap += ((1 - phi) * muFW * area) / Math.max(0.5 * Af * Db[tb]!, 0.02 * Db[tb]!);
                }
                if (bothSolid) {
                  // u_wall = 0 on internal solid walls: on the cell face, or (cut cells) at the mean of the
                  // wall distances of cells L and U, linear along a between their centres.
                  let wd = 0.5 * Db[tb]! * (apa ? Math.max(apa[f]!, 0.04) : 1);
                  if (wdist) {
                    const o = 2 * b + side, h = 0.5 * Db[tb]!;
                    let ws = 0, wn = 0;
                    if (hasL) { const w = wdist[6 * cellL + o]!; ws += w > 0 ? w : h; wn++; }
                    if (hasU) { const w = wdist[6 * cellU + o]!; ws += w > 0 ? w : h; wn++; }
                    wd = Math.max(0.01 * dist0, ws / wn);
                  }
                  ap += (muFW * area) / wd;
                  continue;
                }
                // Viscosity on the CV face (the cell edge shared with the neighbour row): the mean over
                // the fluid cells of both rows, so the diffusive flux leaving this node is the one the
                // neighbour receives (with each node's own mu it was not, which matters once mu varies
                // across rows -- an eddy viscosity rising off a wall).
                if (hasL && fl[cellL]) { muS += mu[cellL]!; muN++; }
                if (hasU && fl[cellU]) { muS += mu[cellU]!; muN++; }
                const muE = muN > 0 ? muS / muN : muF;
                const Dv = (phi * muE * area) / dist, coef = Dv + Math.max(-Fo, 0);
                ap += coef;
                if (st[nbF] === FIXED) src += closedConv ? Dv * ua[nbF]! + Math.max(-Fo, 0) * uConv(nbF, b) : coef * ua[nbF]!;
                else { aN[o6 + 2 + 2 * bi + side] = coef; nb[o6 + 2 + 2 * bi + side] = nbF; }
                const wgt = (0.5 * Db[tb]!) / dist0; // weight of the neighbour
                src -= central * Fo * dc(f, nbF, sg, b, Fo, (1 - wgt) * ua[f]! + wgt * uConv(nbF, b));
              } else {
                // Domain side normal to b: tangential condition from the side map of the adjacent cell.
                const s = 2 * b + side;
                const o0 = b === 0 ? 1 : 0, o1 = b === 2 ? 1 : 2;
                const tc = Math.min(Math.max(t - (hasU ? 0 : 1), 0), Na - 1);
                const rr = o0 === a ? tc : ijk[o0]!, qq = o1 === a ? tc : ijk[o1]!;
                const na = b === 0 ? N1 : N0;
                const m = rr + na * qq;
                const code = this.sym[s]![m]!;
                if (code === 0 || code === 2) {
                  const Dw = (muFW * area) / (0.5 * Db[tb]!);
                  ap += Dw;
                  if (code === 0) src += Dw * this.wallVel[s]![3 * m + a]!;
                }
                // symmetry / outlet: zero shear; an outlet's outflow adds nothing to a_P (see above).
              }
            }
          }
          aP[f] = ap;
          bS[f] = src;
        }

    // Under-relaxation and SIMPLEC d; residual before sweeps.
    let res = 0, scale = 0;
    const dco = this.dcoef[a]!;
    for (let f = 0; f < nf; f++) {
      if (st[f] === FIXED) continue;
      let sum = 0, acc = 0;
      for (let m = 0; m < 6; m++) {
        const c = aN[6 * f + m]!;
        if (c === 0) continue;
        sum += c;
        acc += c * ua[nb[6 * f + m]!]!;
      }
      const r = bS[f]! + acc - aP[f]! * ua[f]!;
      res += Math.abs(r);
      scale += Math.abs(aP[f]! * ua[f]!);
      const apR = aP[f]! / alpha;
      bS[f] += (apR - aP[f]!) * ua[f]!;
      aP[f] = apR;
      const fi = f % d0, fj = Math.floor(f / d0) % d1, fk = Math.floor(f / (d0 * d1));
      const Aa = D[b1][b1 === 0 ? fi : fj]! * D[b2][b2 === 1 ? fj : fk]!;
      dco[f] = (Aa * (apa ? apa[f]! : 1)) / Math.max(apR - sum, 1e-300);
    }
    // Gauss-Seidel sweeps (symmetric order).
    for (let s = 0; s < sweeps; s++)
      for (const fwd of [true, false])
        for (let q = 0; q < nf; q++) {
          const f = fwd ? q : nf - 1 - q;
          if (st[f] === FIXED) continue;
          let acc = bS[f]!;
          for (let m = 0; m < 6; m++) {
            const c = aN[6 * f + m]!;
            if (c === 0) continue;
            acc += c * ua[nb[6 * f + m]!]!;
          }
          ua[f] = acc / aP[f]!;
        }
    if (per[a]) this.syncPeriodic();
    this.lastMomentum[a] = [res, scale];
    return scale > 0 ? res / scale : res;
  }

  /** Net mass outflow per cell, kg/s (fluid cells). */
  massImbalance(out: Float64Array): number {
    const g = this.g;
    const { nx, ny, nz } = g;
    const rho = this.prob.rho;
    const [u, v, w] = this.vel as [Float64Array, Float64Array, Float64Array];
    const ap = this.prob.apert;
    const ax = ap ? ap[0] : null, ay = ap ? ap[1] : null, az = ap ? ap[2] : null;
    const A = (arr: Float32Array | null, f: number) => (arr ? arr[f]! : 1);
    let tot = 0;
    for (let k = 0; k < nz; k++)
      for (let j = 0; j < ny; j++)
        for (let i = 0; i < nx; i++) {
          const c = g.idx(i, j, k);
          if (!this.prob.fluid[c]) {
            out[c] = 0;
            continue;
          }
          const Ax = g.dy[j]! * g.dz[k]!, Ay = g.dx[i]! * g.dz[k]!, Az = g.dx[i]! * g.dy[j]!;
          const m =
            rho * (Ax * (A(ax, i + 1 + (nx + 1) * (j + ny * k)) * u[i + 1 + (nx + 1) * (j + ny * k)]! - A(ax, i + (nx + 1) * (j + ny * k)) * u[i + (nx + 1) * (j + ny * k)]!) +
              Ay * (A(ay, i + nx * (j + 1 + (ny + 1) * k)) * v[i + nx * (j + 1 + (ny + 1) * k)]! - A(ay, i + nx * (j + (ny + 1) * k)) * v[i + nx * (j + (ny + 1) * k)]!) +
              Az * (A(az, i + nx * (j + ny * (k + 1))) * w[i + nx * (j + ny * (k + 1))]! - A(az, i + nx * (j + ny * k)) * w[i + nx * (j + ny * k)]!));
          out[c] = m;
          tot += Math.abs(m);
        }
    return tot;
  }

  /** Pressure-correction operator on the fluid box: g_f = rho A_f d_f on active faces, Dirichlet at outlets. */
  pressureOperator(rhs: Float64Array): FaceOperator {
    const g = this.g;
    const pg = this.pGrid;
    const { nx, ny, nz, n } = pg;
    const [i0, , j0, , k0] = this.box;
    const rho = this.prob.rho;
    const gx = new Float64Array((nx + 1) * ny * nz), gy = new Float64Array(nx * (ny + 1) * nz), gz = new Float64Array(nx * ny * (nz + 1));
    const gbSum = new Float64Array(n);
    const diag = new Float64Array(n);
    const G = [gx, gy, gz];
    const D = [g.dx, g.dy, g.dz];
    const off = [i0, j0, k0];
    for (let a = 0; a < 3; a++) {
      const [d0, d1, d2] = this.fd[a]!;
      const [b1, b2] = a === 0 ? [1, 2] : a === 1 ? [0, 2] : [0, 1];
      const st = this.status[a]!, dco = this.dcoef[a]!;
      const Nf = [g.nx, g.ny, g.nz][a]!, Ns = [nx, ny, nz][a]!;
      const e = [nx + (a === 0 ? 1 : 0), ny + (a === 1 ? 1 : 0)];
      for (let k = 0; k < d2; k++)
        for (let j = 0; j < d1; j++)
          for (let i = 0; i < d0; i++) {
            const f = i + d0 * (j + d1 * k);
            if (st[f] === FIXED) continue;
            const ijk = [i, j, k];
            const Aa = D[b1]![ijk[b1]!]! * D[b2]![ijk[b2]!]!;
            const cond = rho * Aa * (this.prob.apert ? this.prob.apert[a][f]! : 1) * dco[f]!;
            const t = ijk[a]!;
            const l = [i - off[0]!, j - off[1]!, k - off[2]!]; // face, local
            if (st[f] === OUTLET) {
              const ci = [...l];
              ci[a] = t === 0 ? 0 : Ns - 1;
              void Nf;
              const c = pg.idx(ci[0]!, ci[1]!, ci[2]!);
              gbSum[c] += cond;
              diag[c] += cond;
              continue;
            }
            G[a]![l[0]! + e[0]! * (l[1]! + e[1]! * l[2]!)] = cond;
            const lo = [...l];
            lo[a] = l[a]! === 0 ? Ns - 1 : l[a]! - 1; // face 0 of a periodic axis: wrap link
            diag[pg.idx(lo[0]!, lo[1]!, lo[2]!)] += cond;
            diag[pg.idx(l[0]!, l[1]!, l[2]!)] += cond;
          }
    }
    // Solid cells inside the box: identity rows (decoupled, zero right side).
    let pin = -1, dmax = 0;
    for (let k = 0; k < nz; k++)
      for (let j = 0; j < ny; j++)
        for (let i = 0; i < nx; i++) {
          const c = pg.idx(i, j, k);
          if (!this.prob.fluid[g.idx(i + i0, j + j0, k + k0)]) diag[c] = 1;
          else {
            if (pin < 0) pin = c;
            dmax = Math.max(dmax, diag[c]!);
          }
        }
    // Closed domain (no pressure outlet): the correction is defined up to a constant and the operator
    // is singular. Pin one fluid cell to zero correction; with a consistent right side (zero net mass
    // imbalance) the velocity correction is unchanged.
    if (!this.hasOutlet && pin >= 0) {
      gbSum[pin] += dmax;
      diag[pin] += dmax;
    }
    return {
      grid: pg, gx, gy, gz, diag, gbSum, b: rhs, source: new Float64Array(n),
      bCell: new Int32Array(0), bG: new Float64Array(0), bT: new Float64Array(0), bQ: new Float64Array(0), bPatch: new Int16Array(0),
      patchNames: [], sourceNames: [], sourcePower: [],
      ...(this.per.some((x) => x) ? { periodic: this.per } : {}),
    };
  }

  solve(opts: FlowOptions = {}): FlowResult {
    let alphaU = opts.alphaU ?? 0.8;
    const alphaP = opts.alphaP ?? 1, central = opts.central ?? 1;
    const sweeps = opts.momentumSweeps ?? 3, maxOuter = opts.maxOuter ?? 2000, tol = opts.tol ?? 1e-8;
    // On divergence: restore the starting state and relax momentum harder (as GpuSimplec.solve).
    const start = { vel: this.vel.map((v) => Float64Array.from(v)), p: Float64Array.from(this.p), gradP: this.gradP };
    const g = this.g;
    const n = g.n;
    const mimb = new Float64Array(n);
    const pc = new Float64Array(n);
    const history: [number, number][] = [];
    const mScale = this.massScale();
    let outer = 0;
    let converged = false;
    for (; outer < maxOuter; outer++) {
      let rm = 0;
      for (let a = 0; a < 3; a++) this.momentum(a, alphaU, central, sweeps, schemeFlag(opts.scheme));
      // Each component's residual over its own scale, floored at 1e-3 of the largest: a component that
      // is ~0 everywhere (the cross-stream velocity of a developed flow) is otherwise round-off / round-off.
      const smax = Math.max(...this.lastMomentum.map((m) => m[1]));
      for (const [res, sc] of this.lastMomentum) rm = Math.max(rm, sc > 0 ? res / Math.max(sc, 1e-3 * smax) : res);
      const tot = this.massImbalance(mimb);
      const rmass = tot / mScale;
      history.push([rmass, rm]);
      if (!Number.isFinite(rm) || !Number.isFinite(rmass)) {
        if (alphaU <= 0.2) break;
        const a = Math.max(0.2, 0.7 * alphaU);
        opts.log?.(`outer ${outer}: diverged at alphaU ${alphaU.toFixed(2)}; restarting at ${a.toFixed(2)}`);
        alphaU = a;
        this.vel.forEach((v, i) => v.set(start.vel[i]!));
        this.p.set(start.p);
        this.gradP = start.gradP;
        continue;
      }
      if (opts.log && (outer % 50 === 0)) opts.log(`outer ${outer}: mass ${rmass.toExponential(2)} momentum ${rm.toExponential(2)}`);
      if (outer > 2 && rmass < tol && rm < tol) {
        converged = true;
        break;
      }
      const [i0, i1, j0, j1, k0, k1] = this.box;
      const pg = this.pGrid;
      const rhs = new Float64Array(pg.n);
      for (let k = k0; k < k1; k++)
        for (let j = j0; j < j1; j++)
          for (let i = i0; i < i1; i++) rhs[pg.idx(i - i0, j - j0, k - k0)] = -mimb[g.idx(i, j, k)]!;
      const op = this.pressureOperator(rhs);
      const pcs = new Float64Array(pg.n);
      solvePressure(op, rhs, pcs, opts.pTol ?? 1e-2);
      pc.fill(0);
      for (let k = k0; k < k1; k++)
        for (let j = j0; j < j1; j++)
          for (let i = i0; i < i1; i++) pc[g.idx(i, j, k)] = pcs[pg.idx(i - i0, j - j0, k - k0)]!;
      this.applyCorrection(pc, alphaP);
      this.adjustDrive();
    }
    void applyOperator;
    return { outer, converged, history };
  }

  /**
   * One f64 projection: d coefficients from the current momentum operator (no sweeps), then a tight
   * pressure-correction solve and the velocity and pressure corrections. Used after an f32 GPU solve
   * so the face mass fluxes the energy equation sees are conservative to round-off. Returns the
   * scaled mass residual before and after.
   */
  /** PCG iterations, final relative residual and time of the last `project` pressure solve. */
  lastProjection?: { iterations: number; ms: number; relResidual: number; /** Scaled mass residual after. */ mass: number };

  project(opts: { alphaU?: number; central?: number; scheme?: "vanleer" | "central" | "linearUpwind"; tol?: number } = {}): [number, number] {
    const g = this.g;
    const alphaU = opts.alphaU ?? 0.8, central = opts.central ?? 1;
    for (let a = 0; a < 3; a++) this.momentum(a, alphaU, central, 0, schemeFlag(opts.scheme));
    const mimb = new Float64Array(g.n);
    const before = this.massImbalance(mimb);
    const [i0, i1, j0, j1, k0, k1] = this.box;
    const pg = this.pGrid;
    const rhs = new Float64Array(pg.n);
    for (let k = k0; k < k1; k++)
      for (let j = j0; j < j1; j++)
        for (let i = i0; i < i1; i++) rhs[pg.idx(i - i0, j - j0, k - k0)] = -mimb[g.idx(i, j, k)]!;
    const scale0 = this.massScale();
    if (before / scale0 < 1e-13) {
      // Already conservative to round-off: a relative tolerance on a round-off right side cannot be met.
      this.lastProjection = { iterations: 0, ms: 0, relResidual: 0, mass: before / scale0 };
      return [before / scale0, before / scale0];
    }
    const op = this.pressureOperator(rhs);
    const pcs = new Float64Array(pg.n);
    const t0 = performance.now();
    // Tolerance: what the energy equation needs (imbalance ~1e-14 of the inflow), not a fixed fraction of
    // a right side that may already be tiny (an averaged field): 1e-12 of 1e-10 is below round-off.
    let rn = 0;
    for (const v of rhs) rn += v * v;
    rn = Math.sqrt(rn);
    const tolP = opts.tol ?? Math.max(1e-12, Math.min(1e-6, (1e-14 * scale0) / Math.max(rn, 1e-300)));
    const pr = solvePressure(op, rhs, pcs, tolP);
    this.lastProjection = { iterations: pr.iterations, ms: performance.now() - t0, relResidual: pr.relResidual, mass: NaN };
    const pc = new Float64Array(g.n);
    for (let k = k0; k < k1; k++)
      for (let j = j0; j < j1; j++)
        for (let i = i0; i < i1; i++) pc[g.idx(i, j, k)] = pcs[pg.idx(i - i0, j - j0, k - k0)]!;
    this.applyCorrection(pc, 1);
    const scale = this.massScale();
    const after = this.massImbalance(mimb) / scale;
    this.lastProjection.mass = after;
    return [before / scale, after];
  }

  /** Mass flow through the periodic plane (face 0) of the drive axis, kg/s. */
  periodicMassFlow(): number {
    const dr = this.prob.drive;
    if (!dr) return 0;
    let q = 0;
    this.drivePlane((f, A) => { q += this.prob.rho * A * this.vel[dr.axis]![f]!; });
    return q;
  }

  /** Calls cb(face, open area, CV length) for the drive axis's faces at index 0. */
  private drivePlane(cb: (f: number, area: number, ext: number) => void): void {
    const a = this.prob.drive!.axis, g = this.g;
    const [d0, d1, d2] = this.fd[a]!;
    const D = [g.dx, g.dy, g.dz];
    const [b1, b2] = a === 0 ? [1, 2] : a === 1 ? [0, 2] : [0, 1];
    const N = [g.nx, g.ny, g.nz][a]!;
    for (let k = 0; k < (a === 2 ? 1 : d2); k++)
      for (let j = 0; j < (a === 1 ? 1 : d1); j++)
        for (let i = 0; i < (a === 0 ? 1 : d0); i++) {
          const f = i + d0 * (j + d1 * k);
          if (this.status[a]![f] === FIXED) continue;
          const ijk = [i, j, k];
          cb(f, D[b1]![ijk[b1]!]! * D[b2]![ijk[b2]!]! * (this.prob.apert ? this.prob.apert[a][f]! : 1), 0.5 * (D[a]![0]! + D[a]![N - 1]!));
        }
  }

  /** Streamwise-periodic flow: moves gradP so the periodic plane carries the target mass flow, and
   *  shifts the velocities of the drive component by the response d ext dgradP (as OpenFOAM's
   *  meanVelocityForce corrects U by rA dGradP). */
  adjustDrive(): void {
    const dr = this.prob.drive;
    if (!dr) return;
    const a = dr.axis, rho = this.prob.rho;
    let q = 0, dq = 0;
    const dco = this.dcoef[a]!;
    this.drivePlane((f, A, ext) => { q += rho * A * this.vel[a]![f]!; dq += rho * A * dco[f]! * ext; });
    if (!(dq > 0)) return;
    const db = (dr.massFlow - q) / dq;
    this.gradP += db;
    const g = this.g;
    const D = [g.dx, g.dy, g.dz][a]!;
    const N = [g.nx, g.ny, g.nz][a]!;
    const [d0, d1, d2] = this.fd[a]!;
    const st = this.status[a]!, u = this.vel[a]!;
    for (let k = 0; k < d2; k++)
      for (let j = 0; j < d1; j++)
        for (let i = 0; i < d0; i++) {
          const f = i + d0 * (j + d1 * k);
          if (st[f] !== ACTIVE) continue;
          const t = a === 0 ? i : a === 1 ? j : k;
          u[f] += dco[f]! * 0.5 * (D[t === 0 ? N - 1 : t - 1]! + D[t]!) * db;
        }
    this.syncPeriodic();
  }

  /** Mass-flow scale for the residual: total inflow, or (lid-driven) wall speed x side area. */
  massScale(): number {
    if (this.prob.drive) return Math.abs(this.prob.drive.massFlow);
    const g = this.g;
    const D = [g.dx, g.dy, g.dz];
    let inflow = 0;
    for (let a = 0; a < 3; a++) {
      const [d0, d1, d2] = this.fd[a]!;
      const [b1, b2] = a === 0 ? [1, 2] : a === 1 ? [0, 2] : [0, 1];
      for (let k = 0; k < d2; k++)
        for (let j = 0; j < d1; j++)
          for (let i = 0; i < d0; i++) {
            const f = i + d0 * (j + d1 * k);
            if (this.status[a]![f] !== FIXED || this.fixed[a]![f] === 0) continue;
            const ijk = [i, j, k];
            inflow += Math.abs(this.fixed[a]![f]!) * D[b1]![ijk[b1]!]! * D[b2]![ijk[b2]!]! * this.prob.rho * (this.prob.apert ? this.prob.apert[a][f]! : 1);
          }
    }
    if (inflow > 0) return inflow;
    // Pressure-driven between outlets / openings (no fixed inflow): the Bernoulli speed of their pressure
    // difference through their total area.
    let pmin = Infinity, pmax = -Infinity, area = 0;
    for (let a = 0; a < 3; a++) {
      const [d0, d1, d2] = this.fd[a]!;
      const [b1, b2] = a === 0 ? [1, 2] : a === 1 ? [0, 2] : [0, 1];
      for (let k = 0; k < d2; k++)
        for (let j = 0; j < d1; j++)
          for (let i = 0; i < d0; i++) {
            const f = i + d0 * (j + d1 * k);
            if (this.status[a]![f] !== OUTLET) continue;
            const pv = this.pOut[a]![f]!, ijk = [i, j, k];
            pmin = Math.min(pmin, pv); pmax = Math.max(pmax, pv);
            area += D[b1]![ijk[b1]!]! * D[b2]![ijk[b2]!]!;
          }
    }
    if (pmax > pmin) return this.prob.rho * Math.sqrt((2 * (pmax - pmin)) / this.prob.rho) * area;
    return this.prob.rho * Math.max(1e-30, ...this.wallVel.map((w) => w.reduce((m, x) => Math.max(m, Math.abs(x)), 0))) * g.dy[0]! * g.dz[0]! * g.ny;
  }

  /** p += alphaP pc on fluid cells; face velocities += d (pc_L - pc_U). */
  /**
   * Potential-flow start (OpenFOAM's potentialFoam): replaces the velocity on every non-fixed face by
   * the irrotational, divergence-free field that carries the inflow to the outlets (u = -grad phi,
   * one pressure-correction solve with d = 1 / centre distance); p is left unchanged. A solve from
   * rest at high Reynolds number in a long or turning duct can diverge in its first iterations (the
   * whole inflow forced through a stagnant field); from this start it does not (bend90, Re 40 000).
   */
  potentialInit(tol = 1e-8): SolveResult {
    const g = this.g, D = [g.dx, g.dy, g.dz];
    const saved = this.dcoef.map((d) => Float64Array.from(d));
    for (let a = 0; a < 3; a++) {
      const [d0, d1, d2] = this.fd[a]!;
      const st = this.status[a]!, dco = this.dcoef[a]!, ua = this.vel[a]!, h = D[a]!;
      const N = h.length;
      for (let k = 0; k < d2; k++)
        for (let j = 0; j < d1; j++)
          for (let i = 0; i < d0; i++) {
            const f = i + d0 * (j + d1 * k);
            if (st[f] === FIXED) continue;
            const t = a === 0 ? i : a === 1 ? j : k;
            const dist = t === 0 ? (this.per[a] ? 0.5 * (h[0]! + h[N - 1]!) : 0.5 * h[0]!) : t === N ? 0.5 * h[N - 1]! : 0.5 * (h[t - 1]! + h[t]!);
            ua[f] = 0;
            dco[f] = 1 / dist;
          }
    }
    this.syncPeriodic();
    const mimb = new Float64Array(g.n);
    this.massImbalance(mimb);
    const [i0, i1, j0, j1, k0, k1] = this.box;
    const pg = this.pGrid;
    const rhs = new Float64Array(pg.n);
    for (let k = k0; k < k1; k++)
      for (let j = j0; j < j1; j++)
        for (let i = i0; i < i1; i++) rhs[pg.idx(i - i0, j - j0, k - k0)] = -mimb[g.idx(i, j, k)]!;
    const op = this.pressureOperator(rhs);
    const pcs = new Float64Array(pg.n);
    const r = solvePressure(op, rhs, pcs, tol);
    const pc = new Float64Array(g.n);
    for (let k = k0; k < k1; k++)
      for (let j = j0; j < j1; j++)
        for (let i = i0; i < i1; i++) pc[g.idx(i, j, k)] = pcs[pg.idx(i - i0, j - j0, k - k0)]!;
    this.applyCorrection(pc, 0);
    this.dcoef.forEach((d, a) => d.set(saved[a]!));
    return r;
  }

  private applyCorrection(pc: Float64Array, alphaP: number): void {
    const g = this.g;
    for (let c = 0; c < g.n; c++) if (this.prob.fluid[c]) this.p[c] += alphaP * pc[c]!;
    for (let a = 0; a < 3; a++) {
      const [d0, d1, d2] = this.fd[a]!;
      const st = this.status[a]!, dco = this.dcoef[a]!, ua = this.vel[a]!;
      const N = [g.nx, g.ny, g.nz][a]!;
      const sa = a === 0 ? 1 : a === 1 ? g.nx : g.nx * g.ny;
      for (let k = 0; k < d2; k++)
        for (let j = 0; j < d1; j++)
          for (let i = 0; i < d0; i++) {
            const f = i + d0 * (j + d1 * k);
            if (st[f] === FIXED) continue;
            const t = a === 0 ? i : a === 1 ? j : k;
            const cU = i + g.nx * (j + g.ny * k);
            const pL = t > 0 ? pc[cU - sa]! : this.per[a] ? pc[cU + (N - 1) * sa]! : 0;
            const pU = t < N ? pc[cU]! : 0;
            ua[f] += dco[f]! * (pL - pU);
          }
    }
    this.syncPeriodic();
  }

  state(): FlowState {
    return { u: this.vel[0]!, v: this.vel[1]!, w: this.vel[2]!, p: this.p };
  }
}
