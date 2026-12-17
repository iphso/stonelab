// Steady incompressible axisymmetric (R, Z) RANS on a masked uniform grid.
//
//   grid:       uniform h, cells (i, j) at R = r0 + (i + 1/2) h, Z = z0 + (j + 1/2) h; a fluid
//               mask picks the domain (a staircase of any shape, holes allowed); r0 = 0 puts
//               the axis on the domain's inner edge (a symmetry face)
//   velocity:   MAC staggering, u (radial) on r-faces, w (axial) on z-faces. Faces on the
//               edge of the mask are walls (no slip), the axis, or openings with a given
//               normal velocity (inflow or outflow; they must balance)
//   continuity: exact, by construction. The velocity is u_p + curl(psi): u_p a potential
//               flow carrying the openings' fluxes (one Poisson solve), psi a discrete Stokes
//               stream function on the cell corners, 0 on the outer boundary and one free
//               constant per hole (the split of the flow around an obstacle). Every face
//               flux is a difference of two corner values, so each cell's net outflow is
//               zero to round-off whatever psi is, and a scalar transported on these face
//               fluxes conserves mass. Pressure drops out (the curl annihilates gradients),
//               so the solve is one sparse system on the corners per Picard step: no
//               saddle point, no SIMPLE pressure-correction loop.
//   momentum:   the full stress divergence div(nu_eff (grad u + grad u^T)) in axisymmetric
//               form, hoop stress -2 nu_eff u / R^2 included, so a variable eddy viscosity
//               stays conservative; Patankar's hybrid convection on the volumetric face
//               fluxes of the previous iterate (Picard), implicitly under-relaxed. The MAC
//               momentum equations are projected onto the stream-function basis (C^T A C).
//   closure:    "k-epsilon": standard Launder-Spalding k-epsilon with high-Re log-law wall
//               functions (y = h/2), production limited to 10 epsilon (Menter's limiter,
//               against the stagnation-point k anomaly). "laminar": nu_t = 0.
//   solver:     the EHD tier's GridSolver (nested-dissection multifrontal LU; the previous
//               factorization reused as a GMRES preconditioner while it still converges).
//
// At high Reynolds number (nu_t >> nu) the flow scales with the flow rate: u ~ Q, k ~ Q^2,
// epsilon ~ Q^3, nu_t ~ Q, up to the log-law wall functions' weak Re dependence.
//
// Generic: nothing here knows about fusion. neutron/tritium.ts wires it to the blanket tank.

import { GridSolver, type Layout, type SolveStats } from "../ehd/linsolve";
import { type CSC, SparseBuilder } from "../ehd/sparse";

/** A sparse matrix assembled by the same sequence of add() calls every Picard step: the
 * first pass records the pattern and where each call lands in the CSC arrays, later passes
 * only accumulate values (no sort, no duplicate merge, one pattern for the LU's analysis). */
class Assembler {
  private slot: Int32Array | null = null;
  private colPtr: Int32Array | null = null;
  private rowIdx: Int32Array | null = null;
  private val = new Float64Array(0);
  private ri: number[] = []; private ci: number[] = []; private vs: number[] = [];
  private seq = 0;
  constructor(readonly n: number) {}
  begin(): void {
    this.seq = 0;
    if (this.slot) this.val = new Float64Array(this.rowIdx!.length);
    else { this.ri = []; this.ci = []; this.vs = []; }
  }
  add(i: number, j: number, v: number): void {
    if (this.slot) { this.val[this.slot[this.seq++]!] += v; return; }
    this.ri.push(i); this.ci.push(j); this.vs.push(v);
  }
  finish(): CSC {
    const n = this.n;
    if (this.slot) {
      if (this.seq !== this.slot.length) throw new Error(`Assembler: ${this.seq} adds, pattern has ${this.slot.length}`);
      return { n, colPtr: this.colPtr!, rowIdx: this.rowIdx!, val: this.val };
    }
    const m = this.ri.length, count = new Int32Array(n + 1);
    for (let k = 0; k < m; k++) count[this.ci[k]! + 1]++;
    for (let j = 0; j < n; j++) count[j + 1] += count[j]!;
    const next = count.slice(0, n), pos = new Int32Array(m), rows = new Int32Array(m);
    for (let k = 0; k < m; k++) { const p = next[this.ci[k]!]!++; pos[k] = p; rows[p] = this.ri[k]!; }
    // merge duplicates per column: raw position -> merged slot
    const mark = new Int32Array(n).fill(-1), merged = new Int32Array(m), colPtr = new Int32Array(n + 1), rowIdx: number[] = [];
    for (let j = 0; j < n; j++) {
      const start = rowIdx.length;
      for (let p = count[j]!; p < count[j + 1]!; p++) {
        const i = rows[p]!;
        if (mark[i]! >= start) merged[p] = mark[i]!;
        else { mark[i] = rowIdx.length; merged[p] = rowIdx.length; rowIdx.push(i); }
      }
      colPtr[j + 1] = rowIdx.length;
    }
    this.slot = Int32Array.from(pos, (p) => merged[p]!);
    this.colPtr = colPtr; this.rowIdx = Int32Array.from(rowIdx);
    this.val = new Float64Array(rowIdx.length);
    for (let k = 0; k < m; k++) this.val[this.slot[k]!] += this.vs[k]!;
    this.ri = []; this.ci = []; this.vs = [];
    return { n, colPtr, rowIdx: this.rowIdx, val: this.val };
  }
}

export interface AxiGrid {
  /** Inner radius and bottom of the grid, m (r0 >= 0); uniform spacing h, m. */
  r0: number; z0: number; h: number;
  nr: number; nz: number;
  /** 1 = fluid, per cell, index j * nr + i. */
  fluid: Uint8Array;
}

/** A boundary face with a prescribed normal velocity (m/s, along +R or +Z). dir "r": the
 * face between cells (i-1, j) and (i, j); dir "z": between (i, j-1) and (i, j). Exactly one
 * side must be fluid. Inflow openings carry turbulence: k = 1.5 (I |v|)^2 and
 * epsilon = C_mu^0.75 k^1.5 / l. */
export interface Opening { dir: "r" | "z"; i: number; j: number; v: number; intensity?: number; length?: number }

export interface RansOptions {
  /** Molecular kinematic viscosity, m^2/s. */
  nu: number;
  closure: "k-epsilon" | "laminar";
  maxIter: number;
  /** Converged when the largest velocity change in a step < tol x the largest opening speed and nu_t's < 10 tol (relative to its max). */
  tol: number;
  /** Under-relaxation of the velocity and of k, epsilon (solution blending). */
  relaxU: number;
  relaxT: number;
  Cmu: number; C1: number; C2: number; sigmaK: number; sigmaE: number;
  kappa: number; E: number;
  /** Convection of k and epsilon: "upwind" (default: bounded and smooth in the flux) or "hybrid" (as the momentum). */
  turbScheme: "upwind" | "hybrid";
  /** P_k <= prodLimit x epsilon (0 = off). */
  prodLimit: number;
  /** Inflow turbulence intensity and length scale, m (an opening's own values override). */
  intensity: number; length: number;
  /** Warm start from a previous result on the same grid and openings. */
  init?: RansResult;
  /** Body acceleration (m/s^2, radial and axial) at (R, Z): buoyancy of a bubbly or thermally
   * stratified liquid, a Lorentz force over density. Only its curl drives flow (a gradient part
   * is taken up by the pressure, which this formulation never needs). */
  force?: (R: number, Z: number) => [number, number];
  /** The grid's top edge is a free surface: no shear, no wall function (a bath under gas). */
  freeSlipTop?: boolean;
  /** Extra turbulence production, m^2/s^3 per unit volume, at (R, Z): e.g. bubble-induced
   * turbulence (the work of the slip drag dissipated in the bubbles' wakes). Added to k's source,
   * and C_epsB x epsilon / k times it to epsilon's (Pfleger & Becker 2001). */
  turbSource?: (R: number, Z: number) => number;
  CepsB?: number;
  /** Velocity scale for the convergence test, m/s (default: the largest opening speed; a
   * closed, force-driven domain must give one). */
  vRef?: number;
  /** Initial turbulent kinetic energy, m^2/s^2, with epsilon from the inflow length scale: a
   * seed for k-epsilon in a domain with no inflow to carry turbulence in. */
  kInit?: number;
  onIter?: (it: number, du: number, dnut: number) => void;
}
export const RANS_DEFAULTS: RansOptions = {
  nu: 1e-6, closure: "k-epsilon", maxIter: 400, tol: 1e-4, relaxU: 0.8, relaxT: 0.5,
  Cmu: 0.09, C1: 1.44, C2: 1.92, sigmaK: 1.0, sigmaE: 1.3, kappa: 0.41, E: 9.793, prodLimit: 10, turbScheme: "upwind",
  intensity: 0.1, length: 0.05,
};

export interface RansResult {
  grid: AxiGrid;
  /** u on r-faces, index j * (nr + 1) + i (the face between cells i-1 and i); w on z-faces,
   * index j * nr + i (between cells (i, j-1) and (i, j)). m/s; 0 on walls. */
  u: Float64Array; w: Float64Array;
  /** Stokes stream function at the cell corners, index j * (nr + 1) + i, m^3/s / (2 pi):
   * the face flux is the difference of its end corners' psi (scaled by 2 pi). NaN off the fluid. */
  psi: Float64Array;
  /** Per cell (NaN outside the fluid): k (m^2/s^2), epsilon (m^2/s^3), nu_t (m^2/s). */
  k: Float64Array; eps: Float64Array; nut: Float64Array;
  /** Wall shear stress / rho on each wall face, m^2/s^2 (r-faces, z-faces; 0 elsewhere). */
  tauR: Float64Array; tauZ: Float64Array;
  /** Volumetric inflow through the openings, m^3/s. */
  inflow: number;
  iterations: number; converged: boolean;
  /** Largest velocity change per step over the largest opening speed, per iteration. */
  history: number[];
  /** max over cells of |net outflow| / inflow. */
  divergence: number;
  /** Unknowns (stream function, faces, cells) and the three linear solvers' counters. */
  stats: { nPsi: number; nFaces: number; nCells: number; psi: SolveStats; k: SolveStats; eps: SolveStats };
  seconds: number;
}

// face kinds
export const FACE_NONE = 0, FACE_INNER = 1, FACE_WALL = 2, FACE_OPEN = 3, FACE_AXIS = 4;
const INNER = FACE_INNER, WALL = FACE_WALL, OPEN = FACE_OPEN, AXIS = FACE_AXIS;

/** Topology of a masked grid + openings: face kinds, prescribed normal velocities, areas. */
export class AxiMesh {
  readonly g: AxiGrid;
  readonly rKind: Uint8Array; readonly zKind: Uint8Array;
  readonly rVal: Float64Array; readonly zVal: Float64Array;
  readonly rOpen: Int32Array; readonly zOpen: Int32Array; // opening index or -1
  readonly openings: Opening[];
  readonly inflow: number;
  constructor(g: AxiGrid, openings: Opening[]) {
    const { nr, nz } = g;
    this.g = g; this.openings = openings;
    this.rKind = new Uint8Array((nr + 1) * nz); this.zKind = new Uint8Array(nr * (nz + 1));
    this.rVal = new Float64Array((nr + 1) * nz); this.zVal = new Float64Array(nr * (nz + 1));
    this.rOpen = new Int32Array((nr + 1) * nz).fill(-1); this.zOpen = new Int32Array(nr * (nz + 1)).fill(-1);
    for (let j = 0; j < nz; j++) for (let i = 0; i <= nr; i++) {
      const a = this.fluid(i - 1, j), b = this.fluid(i, j);
      this.rKind[j * (nr + 1) + i] = a && b ? INNER : a || b ? (i === 0 && g.r0 === 0 ? AXIS : WALL) : FACE_NONE;
    }
    for (let j = 0; j <= nz; j++) for (let i = 0; i < nr; i++) {
      const a = this.fluid(i, j - 1), b = this.fluid(i, j);
      this.zKind[j * nr + i] = a && b ? INNER : a || b ? WALL : FACE_NONE;
    }
    let qin = 0, qout = 0;
    openings.forEach((o, n) => {
      const kind = o.dir === "r" ? this.rKind : this.zKind;
      const f = o.dir === "r" ? o.j * (nr + 1) + o.i : o.j * nr + o.i;
      if (kind[f] !== WALL) throw new Error(`rans: opening ${n} (${o.dir} ${o.i},${o.j}) is not a wall face`);
      kind[f] = OPEN;
      (o.dir === "r" ? this.rVal : this.zVal)[f] = o.v;
      (o.dir === "r" ? this.rOpen : this.zOpen)[f] = n;
      const q = this.inwardFlux(o);
      if (q > 0) qin += q; else qout -= q;
    });
    if (Math.abs(qin - qout) > 1e-9 * Math.max(qin, qout, 1e-300)) throw new Error(`rans: openings do not balance (in ${qin}, out ${qout} m^3/s)`);
    this.inflow = qin;
  }
  /** Volumetric flux into the fluid through an opening, m^3/s. */
  inwardFlux(o: Opening): number {
    const fluidHigh = this.fluid(o.i, o.j);
    return o.v * (o.dir === "r" ? this.rArea(o.i) : this.zArea(o.i)) * (fluidHigh ? 1 : -1);
  }
  R(i: number): number { return this.g.r0 + (i + 0.5) * this.g.h; }
  /** Area of r-face i (between cells i-1 and i), and of a z-face in column i, m^2. */
  rArea(i: number): number { return 2 * Math.PI * (this.g.r0 + i * this.g.h) * this.g.h; }
  zArea(i: number): number { return 2 * Math.PI * this.R(i) * this.g.h; }
  fluid(i: number, j: number): boolean { const g = this.g; return i >= 0 && j >= 0 && i < g.nr && j < g.nz && g.fluid[j * g.nr + i] === 1; }
}

/** Scales the outflow openings so they carry exactly the inflow. */
export function balanceOpenings(g: AxiGrid, openings: Opening[]): Opening[] {
  const m = new AxiMesh(g, openings.map((o) => ({ ...o, v: 0 })));
  let qin = 0, qout = 0;
  for (const o of openings) { const q = m.inwardFlux(o); if (q > 0) qin += q; else qout -= q; }
  return openings.map((o) => (m.inwardFlux(o) < 0 ? { ...o, v: o.v * qin / qout } : o));
}

/** Potential flow u = grad phi through the mesh's openings (exactly divergence-free on the
 * MAC faces): the particular solution the stream function corrects. */
export function potentialFlow(m: AxiMesh): { u: Float64Array; w: Float64Array } {
  const { nr, nz, h } = m.g;
  const cells: number[] = [];
  for (let c = 0; c < nr * nz; c++) if (m.g.fluid[c]) cells.push(c);
  const idx = new Int32Array(nr * nz).fill(-1);
  cells.forEach((c, a) => { idx[c] = a; });
  const n = cells.length;
  const A = new SparseBuilder(n, 6 * n), rhs = new Float64Array(n);
  // sum_faces G (phi_a - phi_b) = net inflow; pin the first cell (Neumann problem, balanced openings)
  for (let a = 0; a < n; a++) {
    const c = cells[a]!, i = c % nr, j = (c / nr) | 0;
    if (m.rKind[j * (nr + 1) + i + 1] === INNER) {
      const b = idx[c + 1]!, G = m.rArea(i + 1) / h;
      A.add(a, a, G); A.add(b, b, G); A.add(a, b, -G); A.add(b, a, -G);
    }
    if (m.zKind[(j + 1) * nr + i] === INNER) {
      const b = idx[c + nr]!, G = m.zArea(i) / h;
      A.add(a, a, G); A.add(b, b, G); A.add(a, b, -G); A.add(b, a, -G);
    }
    rhs[a] += m.rVal[j * (nr + 1) + i]! * m.rArea(i) - m.rVal[j * (nr + 1) + i + 1]! * m.rArea(i + 1)
      + (m.zVal[j * nr + i]! - m.zVal[(j + 1) * nr + i]!) * m.zArea(i);
  }
  A.add(0, 0, 1e3 * (m.rArea(cells[0]! % nr) + m.zArea(cells[0]! % nr)) / h); // pin (rows sum to zero otherwise)
  const lay: Layout = { cellI: Int32Array.from(cells, (c) => c % nr), cellJ: Int32Array.from(cells, (c) => (c / nr) | 0), ni: nr, nj: nz, periodicJ: false };
  const phi = new GridSolver(lay).solve(A.toCSC(), rhs);
  // flux a -> b = G (phi_a - phi_b): the outflow form above
  const u = Float64Array.from(m.rVal), w = Float64Array.from(m.zVal);
  for (let a = 0; a < n; a++) {
    const c = cells[a]!, i = c % nr, j = (c / nr) | 0;
    if (m.rKind[j * (nr + 1) + i + 1] === INNER) u[j * (nr + 1) + i + 1] = (phi[a]! - phi[idx[c + 1]!]!) / h;
    if (m.zKind[(j + 1) * nr + i] === INNER) w[(j + 1) * nr + i] = (phi[a]! - phi[idx[c + nr]!]!) / h;
  }
  return { u, w };
}

/** Max over cells of |net outflow| / reference flux. */
export function maxDivergence(m: AxiMesh, u: Float64Array, w: Float64Array, ref = m.inflow): number {
  const { nr, nz } = m.g;
  let d = 0;
  for (let j = 0; j < nz; j++) for (let i = 0; i < nr; i++) {
    if (!m.fluid(i, j)) continue;
    const q = u[j * (nr + 1) + i + 1]! * m.rArea(i + 1) - u[j * (nr + 1) + i]! * m.rArea(i) + (w[(j + 1) * nr + i]! - w[j * nr + i]!) * m.zArea(i);
    d = Math.max(d, Math.abs(q));
  }
  return d / ref;
}

/** Solves the steady flow. */
export function solveRans(grid: AxiGrid, openings: Opening[], opts: Partial<RansOptions> = {}): RansResult {
  const t0 = performance.now();
  const o = { ...RANS_DEFAULTS, ...opts };
  const m = new AxiMesh(grid, openings);
  const { nr, nz, h, fluid } = grid;
  const NRF = (nr + 1) * nz, NZF = nr * (nz + 1), NC = nr * nz, NK = (nr + 1) * (nz + 1);
  const rf = (i: number, j: number) => j * (nr + 1) + i, zf = (i: number, j: number) => j * nr + i;
  const ck = (i: number, j: number) => j * (nr + 1) + i;

  // ---- velocity unknowns: the INNER faces (u first, then w)
  const uIdx = new Int32Array(NRF).fill(-1), wIdx = new Int32Array(NZF).fill(-1);
  let nF = 0;
  for (let f = 0; f < NRF; f++) if (m.rKind[f] === INNER) uIdx[f] = nF++;
  for (let f = 0; f < NZF; f++) if (m.zKind[f] === INNER) wIdx[f] = nF++;
  const faceArea = new Float64Array(nF);
  for (let j = 0; j < nz; j++) for (let i = 0; i <= nr; i++) if (uIdx[rf(i, j)]! >= 0) faceArea[uIdx[rf(i, j)]!] = m.rArea(i);
  for (let j = 0; j <= nz; j++) for (let i = 0; i < nr; i++) if (wIdx[zf(i, j)]! >= 0) faceArea[wIdx[zf(i, j)]!] = m.zArea(i);

  // ---- stream-function unknowns: interior corners, plus one per hole (inner boundary loop)
  const cornerFluid = (i: number, j: number) => {
    let c = 0;
    for (const [a, b] of [[i - 1, j - 1], [i, j - 1], [i - 1, j], [i, j]] as const) if (m.fluid(a, b)) c++;
    return c;
  };
  const parent = new Int32Array(NK).map((_, x) => x);
  const find = (x: number): number => { while (parent[x] !== x) { parent[x] = parent[parent[x]!]!; x = parent[x]!; } return x; };
  const unite = (a: number, b: number) => { const ra = find(a), rb = find(b); if (ra !== rb) parent[ra] = rb; };
  const isBoundaryCorner = new Uint8Array(NK);
  for (let j = 0; j < nz; j++) for (let i = 0; i <= nr; i++) {
    const kd = m.rKind[rf(i, j)]!;
    if (kd !== INNER && kd !== 0) { unite(ck(i, j), ck(i, j + 1)); isBoundaryCorner[ck(i, j)] = 1; isBoundaryCorner[ck(i, j + 1)] = 1; }
  }
  for (let j = 0; j <= nz; j++) for (let i = 0; i < nr; i++) {
    const kd = m.zKind[zf(i, j)]!;
    if (kd !== INNER && kd !== 0) { unite(ck(i, j), ck(i + 1, j)); isBoundaryCorner[ck(i, j)] = 1; isBoundaryCorner[ck(i + 1, j)] = 1; }
  }
  // the outer loop holds the first boundary corner in scan order (bottom row first: an extreme point)
  let outerRoot = -1;
  for (let x = 0; x < NK && outerRoot < 0; x++) if (isBoundaryCorner[x]) outerRoot = find(x);
  const psiIdx = new Int32Array(NK).fill(-1);
  const cI: number[] = [], cJ: number[] = [];
  let nPsi = 0;
  for (let j = 0; j <= nz; j++) for (let i = 0; i <= nr; i++) {
    const x = ck(i, j);
    // the projected stencil reaches two corners away, so corners sit 2 x 2 to a layout cell:
    // a one-cell dissection separator then still separates
    if (!isBoundaryCorner[x] && cornerFluid(i, j) === 4) { psiIdx[x] = nPsi++; cI.push(i >> 1); cJ.push(j >> 1); }
  }
  const loopIdx = new Map<number, number>();
  for (let x = 0; x < NK; x++) {
    if (!isBoundaryCorner[x]) continue;
    const r = find(x);
    if (r === outerRoot) continue;
    if (!loopIdx.has(r)) { loopIdx.set(r, nPsi++); cI.push(-1); cJ.push(-1); }
    psiIdx[x] = loopIdx.get(r)!;
  }
  const psiLayout: Layout = { cellI: Int32Array.from(cI), cellJ: Int32Array.from(cJ), ni: (nr >> 1) + 1, nj: (nz >> 1) + 1, periodicJ: false };
  const psiSolver = new GridSolver(psiLayout);
  // C: face velocity = sum_k C[f, k] psi_k. r-face (i, j): flux = 2 pi (psi(i, j+1) - psi(i, j));
  // z-face (i, j): flux = -2 pi (psi(i+1, j) - psi(i, j)). Two entries per face.
  const Cc = new Int32Array(2 * nF).fill(-1), Cv = new Float64Array(2 * nF);
  for (let j = 0; j < nz; j++) for (let i = 0; i <= nr; i++) {
    const f = uIdx[rf(i, j)]!;
    if (f < 0) continue;
    const s = 2 * Math.PI / faceArea[f]!;
    Cc[2 * f] = psiIdx[ck(i, j + 1)]!; Cv[2 * f] = s;
    Cc[2 * f + 1] = psiIdx[ck(i, j)]!; Cv[2 * f + 1] = -s;
  }
  for (let j = 0; j <= nz; j++) for (let i = 0; i < nr; i++) {
    const f = wIdx[zf(i, j)]!;
    if (f < 0) continue;
    const s = 2 * Math.PI / faceArea[f]!;
    Cc[2 * f] = psiIdx[ck(i + 1, j)]!; Cv[2 * f] = -s;
    Cc[2 * f + 1] = psiIdx[ck(i, j)]!; Cv[2 * f + 1] = s;
  }

  // ---- cells (k-epsilon unknowns)
  const cells: number[] = [];
  for (let c = 0; c < NC; c++) if (fluid[c]) cells.push(c);
  const nf = cells.length;
  const cellOf = new Int32Array(NC).fill(-1);
  cells.forEach((c, a) => { cellOf[c] = a; });
  const scalarLayout: Layout = { cellI: Int32Array.from(cells, (c) => c % nr), cellJ: Int32Array.from(cells, (c) => (c / nr) | 0), ni: nr, nj: nz, periodicJ: false };
  const kSolver = new GridSolver(scalarLayout), eSolver = new GridSolver(scalarLayout);

  // ---- state
  const pot = potentialFlow(m);
  const up = pot.u, wp = pot.w;            // particular solution (all faces)
  const u = up.slice(), w = wp.slice();
  let psi = new Float64Array(nPsi);
  const vRef = o.vRef ?? Math.max(...openings.map((x) => Math.abs(x.v)), 1e-30);
  const ke = o.closure === "k-epsilon";
  const inK = openings.map((x) => 1.5 * ((x.intensity ?? o.intensity) * Math.abs(x.v)) ** 2);
  const inE = openings.map((x, q) => o.Cmu ** 0.75 * inK[q]! ** 1.5 / (x.length ?? o.length));
  let kMean = 0, eMean = 0, qIn = 0;
  openings.forEach((x, q) => { const f = m.inwardFlux(x); if (f > 0) { kMean += f * inK[q]!; eMean += f * inE[q]!; qIn += f; } });
  kMean /= Math.max(qIn, 1e-300); eMean /= Math.max(qIn, 1e-300);
  if (o.kInit !== undefined && qIn === 0) { kMean = o.kInit; eMean = o.Cmu ** 0.75 * o.kInit ** 1.5 / o.length; }
  const k = new Float64Array(NC).fill(ke ? kMean : 0), eps = new Float64Array(NC).fill(ke ? Math.max(eMean, 1e-30) : 1);
  const nut = new Float64Array(NC).fill(ke ? o.Cmu * kMean * kMean / Math.max(eMean, 1e-30) : 0);
  // a warm start on this very grid is divergence-free and can be blended with; one resampled
  // from another grid is not, so the first step then takes the solve as it comes
  let blendFirst = true;
  if (o.init) {
    const ig = o.init.grid;
    const same = ig.nr === nr && ig.nz === nz && ig.h === h && ig.r0 === grid.r0 && ig.z0 === grid.z0 && ig.fluid.every((x, c) => x === fluid[c]);
    const src = same ? o.init : resampleFlow(o.init, grid);
    blendFirst = same;
    u.set(src.u); w.set(src.w);
    for (let f = 0; f < NRF; f++) if (m.rKind[f] === OPEN) u[f] = m.rVal[f]!;
    for (let f = 0; f < NZF; f++) if (m.zKind[f] === OPEN) w[f] = m.zVal[f]!;
    if (same) for (let x = 0; x < NK; x++) if (psiIdx[x]! >= 0 && Number.isFinite(o.init.psi[x]!)) psi[psiIdx[x]!] = o.init.psi[x]!;
    for (let c = 0; c < NC; c++) if (fluid[c]) { k[c] = src.k[c]!; eps[c] = src.eps[c]!; nut[c] = src.nut[c]!; }
  }
  const K_FLOOR = 1e-14, E_FLOOR = 1e-20, lMax = Math.max(nr, nz) * h;
  const nuE = (c: number) => o.nu + nut[c]!;
  const yW = h / 2;
  /** Wall shear conductance per unit area (tau_w / rho = c U_tangential), from the k of the adjacent cell(s). */
  const wallC = (kAdj: number) => {
    if (!ke) return o.nu / yW;
    const ut = o.Cmu ** 0.25 * Math.sqrt(Math.max(kAdj, 0));
    const yp = ut * yW / o.nu;
    return yp > 11.63 ? o.kappa * ut / Math.log(o.E * yp) : o.nu / yW;
  };
  const cornerNu = (i: number, j: number) => { // corner (r0 + i h, z0 + j h): mean over the fluid cells around it
    let s = 0, c = 0;
    for (const [a, b] of [[i - 1, j - 1], [i, j - 1], [i - 1, j], [i, j]] as const) if (m.fluid(a, b)) { s += nuE(b * nr + a); c++; }
    return c ? s / c : o.nu;
  };
  // hybrid convection-diffusion: neighbour coefficient for a CV face with outward flux F, conductance D
  const hyb = (F: number, D: number) => Math.max(-F, D - F / 2, 0);
  const tauR = new Float64Array(NRF), tauZ = new Float64Array(NZF);

  const history: number[] = [];
  let converged = false, it = 0;
  // COO momentum matrix, reused
  let cap = 16 * nF;
  let Ar = new Int32Array(cap), Ac = new Int32Array(cap), Av = new Float64Array(cap);
  let na = 0;
  const add = (r: number, c: number, v: number) => {
    if (na === cap) {
      cap *= 2;
      const r2 = new Int32Array(cap), c2 = new Int32Array(cap), v2 = new Float64Array(cap);
      r2.set(Ar); c2.set(Ac); v2.set(Av); Ar = r2; Ac = c2; Av = v2;
    }
    Ar[na] = r; Ac[na] = c; Av[na++] = v;
  };
  const kAsm = new Assembler(nPsi), kAsm2 = new Assembler(nf), eAsm = new Assembler(nf);
  for (; it < o.maxIter; it++) {
    na = 0;
    const b = new Float64Array(nF);
    const uOld = u.slice(), wOld = w.slice();
    // ---- u rows (interior r-faces)
    for (let j = 0; j < nz; j++) for (let i = 1; i < nr; i++) {
      const f = rf(i, j), row = uIdx[f]!;
      if (row < 0) continue;
      const P = j * nr + i - 1, E = j * nr + i;
      const Rf = grid.r0 + i * h, RP = m.R(i - 1), RE = m.R(i);
      let diag = 0;
      const nb = (F: number, D: number, idx: number, val: number) => {
        const a = hyb(F, D);
        diag += a + F;
        if (idx >= 0) add(row, idx, -a); else b[row] += a * val;
      };
      // east / west CV faces (at the cell centres): normal stress, 2 nu
      const Fe = 0.5 * (uOld[rf(i, j)]! * m.rArea(i) + uOld[rf(i + 1, j)]! * m.rArea(i + 1));
      const Fw = 0.5 * (uOld[rf(i - 1, j)]! * m.rArea(i - 1) + uOld[rf(i, j)]! * m.rArea(i));
      nb(Fe, 2 * nuE(E) * 2 * Math.PI * RE, uIdx[rf(i + 1, j)]!, u[rf(i + 1, j)]!);
      nb(-Fw, 2 * nuE(P) * 2 * Math.PI * RP, uIdx[rf(i - 1, j)]!, u[rf(i - 1, j)]!);
      // north / south CV faces (through corners): shear, with the transpose term
      for (const s of [1, -1] as const) {
        const jf = s > 0 ? j + 1 : j, jn = j + s;
        const F = s * 0.5 * (wOld[zf(i - 1, jf)]! * m.zArea(i - 1) + wOld[zf(i, jf)]! * m.zArea(i));
        const nIdx = jn >= 0 && jn < nz ? uIdx[rf(i, jn)]! : -1;
        if (nIdx >= 0) {
          const cw = cornerNu(i, jf) * 2 * Math.PI * Rf;
          nb(F, cw, nIdx, 0);
          // + s nu_c (dw/dr) A: outward diffusive flux, so -s cw (w(i, jf) - w(i-1, jf)) on the left side
          for (const [ii, sg] of [[i, -s * cw], [i - 1, s * cw]] as const) {
            const wi = wIdx[zf(ii, jf)]!;
            if (wi >= 0) add(row, wi, sg); else b[row] -= sg * w[zf(ii, jf)]!;
          }
        } else {
          const kA = m.zKind[zf(i - 1, jf)]!, kB = m.zKind[zf(i, jf)]!;
          if (kA === OPEN && kB === OPEN) {
            if (F > 0) diag += F;                                        // outflow: zero shear
            else nb(F, 2 * cornerNu(i, jf) * 2 * Math.PI * Rf, -1, 0);   // inflow: u = 0 on the face
          } else if (o.freeSlipTop && jn >= nz) {
            /* free surface: no shear */
          } else {
            diag += Math.max(F, 0);
            diag += wallC(0.5 * (k[P]! + k[E]!)) * 2 * Math.PI * Rf * h;  // wall (or a staircase step)
          }
        }
      }
      diag += 2 * 0.5 * (nuE(P) + nuE(E)) * 2 * Math.PI * h * h / Rf;   // hoop stress
      if (o.force) b[row] += o.force(Rf, grid.z0 + (j + 0.5) * h)[0] * 2 * Math.PI * Rf * h * h;
      add(row, row, diag);
    }
    // ---- w rows (interior z-faces)
    for (let j = 1; j < nz; j++) for (let i = 0; i < nr; i++) {
      const f = zf(i, j), row = wIdx[f]!;
      if (row < 0) continue;
      const S = (j - 1) * nr + i, N = j * nr + i;
      const R = m.R(i), Az = m.zArea(i);
      let diag = 0;
      const nb = (F: number, D: number, idx: number, val: number) => {
        const a = hyb(F, D);
        diag += a + F;
        if (idx >= 0) add(row, idx, -a); else b[row] += a * val;
      };
      const Fn = 0.5 * (wOld[zf(i, j)]! + wOld[zf(i, j + 1)]!) * Az, Fs = 0.5 * (wOld[zf(i, j - 1)]! + wOld[zf(i, j)]!) * Az;
      nb(Fn, 2 * nuE(N) * 2 * Math.PI * R, wIdx[zf(i, j + 1)]!, w[zf(i, j + 1)]!);
      nb(-Fs, 2 * nuE(S) * 2 * Math.PI * R, wIdx[zf(i, j - 1)]!, w[zf(i, j - 1)]!);
      for (const s of [1, -1] as const) {
        const ir = s > 0 ? i + 1 : i, inb = i + s;
        const Ar_ = 2 * Math.PI * (grid.r0 + ir * h);   // CV face area / h
        const F = s * 0.5 * (uOld[rf(ir, j - 1)]! + uOld[rf(ir, j)]!) * m.rArea(ir);
        const nIdx = inb >= 0 && inb < nr ? wIdx[zf(inb, j)]! : -1;
        if (nIdx >= 0) {
          const cu = cornerNu(ir, j) * Ar_;
          nb(F, cu, nIdx, 0);
          for (const [jj, sg] of [[j, -s * cu], [j - 1, s * cu]] as const) {
            const ui = uIdx[rf(ir, jj)]!;
            if (ui >= 0) add(row, ui, sg); else b[row] -= sg * u[rf(ir, jj)]!;
          }
        } else {
          const kA = m.rKind[rf(ir, j - 1)]!, kB = m.rKind[rf(ir, j)]!;
          if (kA === AXIS || kB === AXIS) { /* symmetry: no shear */ } else if (kA === OPEN && kB === OPEN) {
            if (F > 0) diag += F;
            else nb(F, 2 * cornerNu(ir, j) * Ar_, -1, 0);
          } else {
            diag += Math.max(F, 0);
            diag += wallC(0.5 * (k[S]! + k[N]!)) * Ar_ * h;
          }
        }
      }
      if (o.force) b[row] += o.force(R, grid.z0 + j * h)[1] * 2 * Math.PI * R * h * h;
      add(row, row, diag);
    }
    // ---- project: (C^T A C) psi = C^T (b - A u_p)
    const upv = new Float64Array(nF);
    for (let f = 0; f < NRF; f++) if (uIdx[f]! >= 0) upv[uIdx[f]!] = up[f]!;
    for (let f = 0; f < NZF; f++) if (wIdx[f]! >= 0) upv[wIdx[f]!] = wp[f]!;
    const r = b.slice();
    for (let t = 0; t < na; t++) r[Ar[t]!] -= Av[t]! * upv[Ac[t]!]!;
    const K = kAsm, rhs = new Float64Array(nPsi);
    K.begin();
    for (let t = 0; t < na; t++) {
      const fr = Ar[t]!, fc = Ac[t]!, v = Av[t]!;
      for (let x = 0; x < 2; x++) {
        const kr = Cc[2 * fr + x]!;
        if (kr < 0) continue;
        const cr = Cv[2 * fr + x]! * v;
        for (let y = 0; y < 2; y++) { const kc = Cc[2 * fc + y]!; if (kc >= 0) K.add(kr, kc, cr * Cv[2 * fc + y]!); }
      }
    }
    for (let f = 0; f < nF; f++) for (let x = 0; x < 2; x++) { const kr = Cc[2 * f + x]!; if (kr >= 0) rhs[kr] += Cv[2 * f + x]! * r[f]!; }
    const Kc = K.finish();
    psi = psiSolver.solve(Kc, rhs, it > 0, 1e-8, 8) as Float64Array<ArrayBuffer>;
    let du = 0;
    const setFace = (arr: Float64Array, fIdx: Int32Array, part: Float64Array, NN: number) => {
      for (let f = 0; f < NN; f++) {
        const q = fIdx[f]!;
        if (q < 0) continue;
        let v = part[f]!;
        for (let x = 0; x < 2; x++) { const kk = Cc[2 * q + x]!; if (kk >= 0) v += Cv[2 * q + x]! * psi[kk]!; }
        // relax the solution (blends of divergence-free fields stay divergence-free); an implicit
        // diagonal relaxation would stall the smooth modes a direct solve otherwise kills at once
        if (it > 0 || blendFirst) v = o.relaxU * v + (1 - o.relaxU) * arr[f]!;
        du = Math.max(du, Math.abs(v - arr[f]!));
        arr[f] = v;
      }
    };
    setFace(u, uIdx, up, NRF); setFace(w, wIdx, wp, NZF);

    // ---- k-epsilon
    let dnut = 0;
    if (ke) {
      const Pk = new Float64Array(nf), wallCell = new Uint8Array(nf), Sb = new Float64Array(nf);
      for (let a = 0; a < nf; a++) {
        const c = cells[a]!, i = c % nr, j = (c / nr) | 0, R = m.R(i);
        const ue = u[rf(i + 1, j)]!, uw = u[rf(i, j)]!, wn = w[zf(i, j + 1)]!, ws = w[zf(i, j)]!;
        const dudr = (ue - uw) / h, hoop = 0.5 * (ue + uw) / R, dwdz = (wn - ws) / h;
        let g2 = 0, gc = 0;
        for (const [ci, cj] of [[i, j], [i + 1, j], [i, j + 1], [i + 1, j + 1]] as const) {
          if (cornerFluid(ci, cj) !== 4) continue;   // interior corners only (walls: the log law below)
          const gam = (u[rf(ci, cj)]! - u[rf(ci, cj - 1)]!) / h + (w[zf(ci, cj)]! - w[zf(ci - 1, cj)]!) / h;
          g2 += gam * gam; gc++;
        }
        Pk[a] = nut[c]! * (2 * (dudr * dudr + hoop * hoop + dwdz * dwdz) + (gc ? g2 / gc : 0));
        // wall faces: log-law production; epsilon is fixed in these cells
        const uc = 0.5 * (ue + uw), wc = 0.5 * (wn + ws);
        const kk = Math.max(k[c]!, K_FLOOR), ut = o.Cmu ** 0.25 * Math.sqrt(kk);
        let pw = 0, nw = 0;
        const topSlip = o.freeSlipTop && j === nz - 1;
        for (const [kind, vt, top] of [[m.rKind[rf(i, j)]!, wc, false], [m.rKind[rf(i + 1, j)]!, wc, false], [m.zKind[zf(i, j)]!, uc, false], [m.zKind[zf(i, j + 1)]!, uc, topSlip]] as const) {
          if (kind !== WALL || top) continue;
          nw++;
          pw += wallC(kk) * Math.abs(vt) * ut / (o.kappa * yW);
        }
        if (nw) { wallCell[a] = 1; Pk[a] = pw; }
        if (o.prodLimit > 0) Pk[a] = Math.min(Pk[a]!, o.prodLimit * Math.max(eps[c]!, E_FLOOR));
        if (o.turbSource && !nw) Sb[a] = Math.max(o.turbSource(R, grid.z0 + (j + 0.5) * h), 0);
      }
      const transport = (asm: Assembler, sigma: number, inVal: number[], fixedWall: boolean,
                         src: (a: number, c: number, V: number) => [number, number], solver: GridSolver, wallVal: (a: number) => number) => {
        const B = asm, rhs = new Float64Array(nf), dg = new Float64Array(nf);
        B.begin();
        const face = (a: number, bb: number, F: number, cA: number, cB: number, area: number) => {
          const D = (o.nu + 0.5 * (nut[cA]! + nut[cB]!) / sigma) * area / h;
          // upwind for the turbulence (bounded, smooth in F): the hybrid switch at Pe = 2 made
          // Picard two-cycles in the jet's shear layer
          const aB = o.turbScheme === "upwind" ? Math.max(-F, 0) + D : hyb(F, D), aA = o.turbScheme === "upwind" ? Math.max(F, 0) + D : hyb(-F, D);
          dg[a] += aB + F; B.add(a, bb, fixedWall && wallCell[a] ? 0 : -aB);
          dg[bb] += aA - F; B.add(bb, a, fixedWall && wallCell[bb] ? 0 : -aA);
        };
        for (let a = 0; a < nf; a++) {
          const c = cells[a]!, i = c % nr, j = (c / nr) | 0;
          if (m.rKind[rf(i + 1, j)] === INNER) face(a, cellOf[c + 1]!, u[rf(i + 1, j)]! * m.rArea(i + 1), c, c + 1, m.rArea(i + 1));
          if (m.zKind[zf(i, j + 1)] === INNER) face(a, cellOf[c + nr]!, w[zf(i, j + 1)]! * m.zArea(i), c, c + nr, m.zArea(i));
          for (const [kind, op, F] of [
            [m.rKind[rf(i + 1, j)]!, m.rOpen[rf(i + 1, j)]!, u[rf(i + 1, j)]! * m.rArea(i + 1)],
            [m.rKind[rf(i, j)]!, m.rOpen[rf(i, j)]!, -u[rf(i, j)]! * m.rArea(i)],
            [m.zKind[zf(i, j + 1)]!, m.zOpen[zf(i, j + 1)]!, w[zf(i, j + 1)]! * m.zArea(i)],
            [m.zKind[zf(i, j)]!, m.zOpen[zf(i, j)]!, -w[zf(i, j)]! * m.zArea(i)],
          ] as const) {
            if (kind !== OPEN) continue;
            if (F > 0) dg[a] += F; else rhs[a] += -F * inVal[op]!;
          }
          const [sp, sc] = src(a, c, 2 * Math.PI * m.R(i) * h * h);
          dg[a] += sp; rhs[a] += sc;
        }
        for (let a = 0; a < nf; a++) {
          if (fixedWall && wallCell[a]) { B.add(a, a, 1); rhs[a] = wallVal(a); continue; }
          B.add(a, a, dg[a]!);
        }
        const Bc = B.finish();
        // exact (fresh LU) solves: k and epsilon span ten decades across the tank, and a
        // GMRES tolerance relative to the jet's values leaves the quiet cells' epsilon at
        // noise level, sometimes negative, which feeds a two-cycle through the limiter
        return solver.solve(Bc, rhs, false);
      };
      const kNew = transport(kAsm2, o.sigmaK, inK, false, (a, c, V) => [Math.max(eps[c]!, E_FLOOR) / Math.max(k[c]!, K_FLOOR) * V, (Pk[a]! + Sb[a]!) * V], kSolver, () => 0);
      const eNew = transport(eAsm, o.sigmaE, inE, true, (a, c, V) => {
        const rr = Math.max(eps[c]!, E_FLOOR) / Math.max(k[c]!, K_FLOOR);
        return [o.C2 * rr * V, (o.C1 * Pk[a]! + (o.CepsB ?? 1.44) * Sb[a]!) * rr * V];
      }, eSolver, (a) => o.Cmu ** 0.75 * Math.max(kNew[a]!, K_FLOOR) ** 1.5 / (o.kappa * yW));
      let nutMax = 0;
      for (let a = 0; a < nf; a++) {
        const c = cells[a]!;
        k[c] = Math.max(o.relaxT * kNew[a]! + (1 - o.relaxT) * k[c]!, K_FLOOR);  // (k, epsilon blends need no divergence)
        // the turbulent length scale k^1.5 / epsilon stays below the domain's size (a bound that
        // only binds where epsilon has collapsed)
        eps[c] = Math.max(o.relaxT * eNew[a]! + (1 - o.relaxT) * eps[c]!, E_FLOOR, o.Cmu ** 0.75 * k[c]! ** 1.5 / lMax);
        // nu_t may at most double or halve per step: k / epsilon spikes in a few cells while the
        // flow reorganises would otherwise feed straight back into the momentum (the converged
        // field is untouched: the clip is inactive at the fixed point)
        const nn = Math.min(Math.max(o.Cmu * k[c]! * k[c]! / eps[c]!, 0.5 * nut[c]!), 2 * nut[c]! + o.nu);
        dnut = Math.max(dnut, Math.abs(nn - nut[c]!));
        nutMax = Math.max(nutMax, nn);
        nut[c] = nn;
      }
      dnut /= Math.max(nutMax, 1e-30);
    }
    const rel = du / vRef;
    history.push(rel);
    o.onIter?.(it, rel, dnut);
    if (it > 2 && rel < o.tol && dnut < 10 * o.tol) { converged = true; it++; break; }
  }
  // wall shear, for diagnostics (tau / rho on each wall face)
  for (let j = 0; j < nz; j++) for (let i = 0; i <= nr; i++) {
    if (m.rKind[rf(i, j)] !== WALL) continue;
    const c = m.fluid(i, j) ? j * nr + i : j * nr + i - 1;
    tauR[rf(i, j)] = wallC(k[c]!) * 0.5 * (w[zf(c % nr, j)]! + w[zf(c % nr, j + 1)]!);
  }
  for (let j = 0; j <= nz; j++) for (let i = 0; i < nr; i++) {
    if (m.zKind[zf(i, j)] !== WALL) continue;
    const c = m.fluid(i, j) ? j * nr + i : (j - 1) * nr + i;
    const jc = (c / nr) | 0;
    tauZ[zf(i, j)] = wallC(k[c]!) * 0.5 * (u[rf(i, jc)]! + u[rf(i + 1, jc)]!);
  }
  const psiOut = new Float64Array(NK).fill(NaN);
  for (let x = 0; x < NK; x++) {
    if (psiIdx[x]! >= 0) psiOut[x] = psi[psiIdx[x]!]!;
    else if (isBoundaryCorner[x] && find(x) === outerRoot) psiOut[x] = 0;
  }
  const nan = (a: Float64Array) => { for (let c = 0; c < NC; c++) if (!fluid[c]) a[c] = NaN; return a; };
  return {
    grid, u, w, psi: psiOut, k: nan(k), eps: nan(eps), nut: nan(nut), tauR, tauZ, inflow: m.inflow,
    iterations: it, converged, history, divergence: maxDivergence(m, u, w, m.inflow || vRef * h * h),
    stats: { nPsi, nFaces: nF, nCells: nf, psi: psiSolver.stats, k: kSolver.stats, eps: eSolver.stats },
    seconds: (performance.now() - t0) / 1000,
  };
}

/** A converged flow resampled onto another grid (a warm start after a geometry change):
 * cell values from the nearest fluid cell of the old grid, face velocities as the mean of
 * their two cells. Not divergence-free; solveRans takes the first step unblended. */
export function resampleFlow(r: RansResult, g: AxiGrid): Pick<RansResult, "u" | "w" | "k" | "eps" | "nut"> {
  const o = r.grid, { nr, nz, h } = g;
  const near = new Int32Array(nr * nz).fill(-1);
  const oldFluid = (i: number, j: number) => i >= 0 && j >= 0 && i < o.nr && j < o.nz && o.fluid[j * o.nr + i] === 1;
  for (let j = 0; j < nz; j++) for (let i = 0; i < nr; i++) {
    if (!g.fluid[j * nr + i]) continue;
    const fi = (g.r0 + (i + 0.5) * h - o.r0) / o.h - 0.5, fj = (g.z0 + (j + 0.5) * h - o.z0) / o.h - 0.5;
    const i0 = Math.round(fi), j0 = Math.round(fj);
    let best = -1, bd = Infinity;
    for (let rad = 0; rad <= 6 && best < 0; rad++) {
      for (let dj = -rad; dj <= rad; dj++) for (let di = -rad; di <= rad; di++) {
        if (Math.max(Math.abs(di), Math.abs(dj)) !== rad || !oldFluid(i0 + di, j0 + dj)) continue;
        const d = (i0 + di - fi) ** 2 + (j0 + dj - fj) ** 2;
        if (d < bd) { bd = d; best = (j0 + dj) * o.nr + i0 + di; }
      }
    }
    near[j * nr + i] = best;
  }
  const cu = (c: number) => 0.5 * (r.u[((c / o.nr) | 0) * (o.nr + 1) + (c % o.nr)]! + r.u[((c / o.nr) | 0) * (o.nr + 1) + (c % o.nr) + 1]!);
  const cw = (c: number) => 0.5 * (r.w[c]! + r.w[c + o.nr]!);
  const cell = (arr: Float64Array, fb: number) => { const out = new Float64Array(nr * nz).fill(NaN); near.forEach((c, x) => { if (g.fluid[x]) out[x] = c >= 0 ? arr[c]! : fb; }); return out; };
  const mean = (a: Float64Array) => { let s = 0, n = 0; for (const v of a) if (Number.isFinite(v)) { s += v; n++; } return n ? s / n : 0; };
  const k = cell(r.k, mean(r.k)), eps = cell(r.eps, mean(r.eps)), nut = cell(r.nut, mean(r.nut));
  const ucell = new Float64Array(nr * nz), wcell = new Float64Array(nr * nz);
  near.forEach((c, x) => { if (c >= 0) { ucell[x] = cu(c); wcell[x] = cw(c); } });
  const u = new Float64Array((nr + 1) * nz), w = new Float64Array(nr * (nz + 1));
  for (let j = 0; j < nz; j++) for (let i = 1; i < nr; i++) {
    const a = j * nr + i - 1, b = a + 1;
    if (g.fluid[a] && g.fluid[b]) u[j * (nr + 1) + i] = 0.5 * (ucell[a]! + ucell[b]!);
  }
  for (let j = 1; j < nz; j++) for (let i = 0; i < nr; i++) {
    const a = (j - 1) * nr + i, b = a + nr;
    if (g.fluid[a] && g.fluid[b]) w[j * nr + i] = 0.5 * (wcell[a]! + wcell[b]!);
  }
  return { u, w, k, eps, nut };
}
