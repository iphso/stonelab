/** Implicit time integration of 1-D coupled systems (method of lines, finite volume): backward
 * Euler with a damped Newton solve, the Jacobian built by coloured finite differences and
 * factored as a block-tridiagonal system. Adaptive steps drive toward steady state (pseudo-
 * transient continuation), the standard route for stiff edge-plasma and reaction-diffusion
 * problems (SD1D, DIV1D, UEDGE all do some form of it).
 *
 * The system supplies rhs(u) = du/dt for the whole state, with u laid out cell-major
 * (u[i * nVars + v]), and a stencil of one neighbour each side: rhs at cell i may read cells
 * i-1, i, i+1 only. That makes the Jacobian block-tridiagonal and lets 3 * nVars rhs calls
 * build it (cells with equal i mod 3 are perturbed together). */

import { FrontalLU, FrontalPivotError, getFrontalEngine } from "../ehd/frontal";
import type { CSC } from "../ehd/sparse";

export interface System1D {
  nCells: number;
  nVars: number;
  rhs(u: Float64Array, out: Float64Array): void;
  /** Typical magnitude per variable (for FD steps and norms). Default 1. */
  scale?: ArrayLike<number>;
  /** Keep u admissible after a Newton update (e.g. clamp densities positive). */
  project?(u: Float64Array): void;
  /** Optional variable colouring within a cell: groups of variables perturbed together when building the
   * Jacobian, with `varRows(v)` the variables (rows) of a cell block that variable v can affect. Groups must
   * not share rows. Default: every variable alone, affecting every row. (A stack of coupled tubes, whose
   * variables only reach the neighbouring tubes, needs ~3 x per-tube nVars colours instead of all of them.) */
  varGroups?: number[][];
  varRows?(v: number): number[];
  /** Optional 2-D layout of a cell's variables: variable v sits in column gridCol(v) of gridCols (e.g. a stack
   * of flux tubes, column = tube). With it and varRows, and a resident frontal engine installed
   * (setFrontalEngine: wasm-compute-kit's Multifrontal), each Newton system is solved as a sparse
   * nested-dissection LU on the (cell, column) grid instead of dense block Thomas (3.5x at 18 tubes x 5 vars);
   * a front without a pivot falls back to block Thomas. */
  gridCols?: number;
  gridCol?(v: number): number;
}

export interface StepStats {
  dt: number;
  newtonIterations: number;
  converged: boolean;
  /** Scaled max-norm of the final Newton residual. */
  residual: number;
}

/** Block-tridiagonal solve in place: blocks are nv x nv row-major; A[i] couples cell i to i-1,
 * B[i] to itself, C[i] to i+1. Overwrites B, C and rhs; returns the solution in rhs. Uses dense
 * LU with partial pivoting on each diagonal block (block Thomas). The row operations of each block's
 * LU are applied to all of C_i at once, so every inner loop runs along a contiguous row, and zeros in
 * A_i (most of it: tube k couples to k-1..k+1 only) and in the L/U factors are skipped (1.6x at 18 tubes). */
export function solveBlockTridiagonal(n: number, nv: number, A: Float64Array, B: Float64Array, C: Float64Array, d: Float64Array): void {
  const bs = nv * nv;
  const piv = new Int32Array(nv);
  for (let i = 0; i < n; i++) {
    const o = i * bs, dv = i * nv;
    if (i > 0) {
      // B_i -= A_i C'_{i-1}; d_i -= A_i d'_{i-1}  (row r of B_i gets a_rk x row k of C'; A_i is mostly zeros)
      const op = o - bs, dp = dv - nv;
      for (let r = 0; r < nv; r++) {
        const br = o + r * nv; let s = 0;
        for (let k = 0; k < nv; k++) {
          const a = A[o + r * nv + k]; if (a === 0) continue;
          const ck = op + k * nv;
          for (let c = 0; c < nv; c++) B[br + c] -= a * C[ck + c];
          s += a * d[dp + k];
        }
        d[dv + r] -= s;
      }
    }
    // LU of B_i in place (partial pivoting), row operations applied at once to C_i (all columns) and d_i.
    const last = i === n - 1;
    for (let k = 0; k < nv; k++) {
      let p = k, best = Math.abs(B[o + k * nv + k]);
      for (let r = k + 1; r < nv; r++) { const v = Math.abs(B[o + r * nv + k]); if (v > best) { best = v; p = r; } }
      piv[k] = p;
      if (best === 0) throw new Error("solveBlockTridiagonal: singular diagonal block");
      if (p !== k) {
        for (let c = 0; c < nv; c++) { const t = B[o + k * nv + c]; B[o + k * nv + c] = B[o + p * nv + c]; B[o + p * nv + c] = t; }
        if (!last) for (let c = 0; c < nv; c++) { const t = C[o + k * nv + c]; C[o + k * nv + c] = C[o + p * nv + c]; C[o + p * nv + c] = t; }
        const t = d[dv + k]; d[dv + k] = d[dv + p]; d[dv + p] = t;
      }
      const inv = 1 / B[o + k * nv + k], bk = o + k * nv;
      for (let r = k + 1; r < nv; r++) {
        const br = o + r * nv, f = B[br + k] * inv;
        if (f === 0) continue;
        B[br + k] = f;
        for (let c = k + 1; c < nv; c++) B[br + c] -= f * B[bk + c];
        if (!last) for (let c = 0; c < nv; c++) C[br + c] -= f * C[bk + c];
        d[dv + r] -= f * d[dv + k];
      }
    }
    // Back substitution with U: rows of C'_i and d'_i.
    for (let r = nv - 1; r >= 0; r--) {
      const br = o + r * nv;
      for (let k = r + 1; k < nv; k++) {
        const u = B[br + k]; if (u === 0) continue;
        const ck = o + k * nv;
        if (!last) for (let c = 0; c < nv; c++) C[br + c] -= u * C[ck + c];
        d[dv + r] -= u * d[dv + k];
      }
      const inv = 1 / B[br + r];
      if (!last) for (let c = 0; c < nv; c++) C[br + c] *= inv;
      d[dv + r] *= inv;
    }
  }
  for (let i = n - 2; i >= 0; i--) {
    const o = i * bs;
    for (let r = 0; r < nv; r++) {
      let s = 0;
      for (let k = 0; k < nv; k++) s += C[o + r * nv + k] * d[(i + 1) * nv + k];
      d[i * nv + r] -= s;
    }
  }
}

export interface Implicit1DOptions {
  /** Newton stops when the scaled max-norm of the update is below this. */
  newtonTol?: number;
  maxNewton?: number;
  /** Relative FD perturbation (times max(|u|, scale)). */
  fdEps?: number;
  /** Finite-difference perturbation floor, as a fraction of the variable scale: h = fdEps max(|u|, fdFloor scale).
   * Default 1. Well below 1 for states far under their scale (e.g. 1e16 m^-3, few-eV cells beside a 1e19 / 1e3
   * scale), where a full-scale floor perturbs T by ~0.5% and the Jacobian's sheath / ionisation terms go inexact. */
  fdFloor?: number;
  /** Reject a converged step (the caller then cuts dt) if a listed variable -- positive quantities
   * such as density or energy -- changes by more than this factor anywhere (relative to
   * max(|u|, scale)). Guards against Newton landing on a far, non-physical root in one step (e.g.
   * 8 eV -> 7 keV when a large source is switched on). Off by default. */
  stepGrowth?: { vars: number[]; factor: number };
  /** Reject a Newton-converged step whose state is not admissible (e.g. a physical bound broken),
   * exactly like a failed step: state restored, the caller cuts dt. Guards pseudo-transient
   * marches against converging, step by small step, onto a runaway branch. */
  admissible?: (u: Float64Array, uOld?: Float64Array) => boolean;
  /** Scale rows and columns by the variable scales before the block solve (equilibration). Off by default
   * (bit-for-bit with earlier results); the stacked multi-tube system needs it. */
  equilibrate?: boolean;
  /** Newton iterations for a steady (dt >= 1e20) step; default 4 x maxNewton. */
  maxNewtonSteady?: number;
}

/**
 * One scalar parameter lambda of the rhs made an unknown, closed by one scalar equation c(u) = 0
 * (e.g. an impurity fraction found so that a front sits at a prescribed place). Newton then solves
 * the bordered system [J_G, -f_lambda; c_u, 0] by two block-tridiagonal solves per iteration.
 */
export interface Constraint1D {
  get(): number;
  set(lambda: number): void;
  /** c(u). Sign convention: lambda relaxes as d(lambda)/dt = c/tau, so c must DECREASE as lambda increases
   * (e.g. c = 1 - n/n_target for a fuelling amplitude); the opposite sign drives lambda away from c = 0. */
  residual(u: Float64Array): number;
  /** Pseudo-time scale on which lambda relaxes toward c = 0 (default 1e-3). */
  tau?: number;
  /** Largest total change of lambda within one time step (default 0.05). */
  maxStepChange?: number;
  /** Largest Newton change of lambda per iteration (default 0.5). */
  maxStep?: number;
}

/** Backward-Euler integrator with Newton + coloured-FD block-tridiagonal Jacobian. */
export class Implicit1D {
  readonly n: number;
  readonly nv: number;
  private readonly sc: Float64Array;
  private readonly A: Float64Array;
  private readonly B: Float64Array;
  private readonly C: Float64Array;
  private readonly f0: Float64Array;
  private readonly f1: Float64Array;
  private readonly up: Float64Array;
  private readonly res: Float64Array;
  rhsCalls = 0;
  private rowsOf?: number[][];
  /** Sparse path (System1D.gridCols): the Jacobian's CSC pattern, the block entry each value comes from
   * (index into [A | B | C]), and the symbolic analysis, all built once. */
  private grid?: { A: CSC; src: Int32Array; lu: FrontalLU };
  /** Linear solves by path (sparse frontal, block Thomas, frontal pivot failures that fell back). */
  linStats = { frontal: 0, thomas: 0, fallback: 0 };

  constructor(private readonly sys: System1D, private readonly opts: Implicit1DOptions = {}) {
    this.n = sys.nCells;
    this.nv = sys.nVars;
    const N = this.n * this.nv, bs = this.nv * this.nv;
    this.sc = Float64Array.from({ length: this.nv }, (_, v) => sys.scale?.[v] ?? 1);
    this.A = new Float64Array(this.n * bs);
    this.B = new Float64Array(this.n * bs);
    this.C = new Float64Array(this.n * bs);
    this.f0 = new Float64Array(N);
    this.f1 = new Float64Array(N);
    this.up = new Float64Array(N);
    this.res = new Float64Array(N);
  }

  private gridLU(): { A: CSC; src: Int32Array; lu: FrontalLU } | undefined {
    if (this.grid) return this.grid;
    const { n, nv, sys } = this;
    if (!sys.gridCols || !sys.gridCol || !sys.varRows || !getFrontalEngine()) return undefined;
    const bs = nv * nv, N = n * nv;
    const rowsOf = Array.from({ length: nv }, (_, v) => { const r = new Set(sys.varRows!(v)); r.add(v); return [...r].sort((a, b) => a - b); });
    const colPtr = new Int32Array(N + 1), rows: number[] = [], src: number[] = [];
    for (let i = 0; i < n; i++) for (let c = 0; c < nv; c++) {
      // column (cell i, var c): rows of cells j = i-1..i+1; row cell j sees column cell i in its C (i = j+1), B or A (i = j-1) block
      for (let j = Math.max(0, i - 1); j <= Math.min(n - 1, i + 1); j++) {
        const base = (j === i + 1 ? 0 : j === i ? 1 : 2) * n * bs + j * bs;
        for (const r of rowsOf[c]) { rows.push(j * nv + r); src.push(base + r * nv + c); }
      }
      colPtr[i * nv + c + 1] = rows.length;
    }
    const A: CSC = { n: N, colPtr, rowIdx: Int32Array.from(rows), val: new Float64Array(rows.length) };
    const cellI = Int32Array.from({ length: N }, (_, u) => Math.floor(u / nv));
    const cellJ = Int32Array.from({ length: N }, (_, u) => sys.gridCol!(u % nv));
    this.grid = { A, src: Int32Array.from(src), lu: new FrontalLU(A, cellI, cellJ, n, sys.gridCols) };
    return this.grid;
  }

  /** Solve [A B C] x = r in place (blocks may be overwritten). */
  private linSolve(A: Float64Array, B: Float64Array, C: Float64Array, r: Float64Array): void {
    const g = this.gridLU();
    if (g) {
      const nb = this.n * this.nv * this.nv, v = g.A.val, src = g.src;
      for (let q = 0; q < src.length; q++) { const s = src[q]; v[q] = s < nb ? A[s] : s < 2 * nb ? B[s - nb] : C[s - 2 * nb]; }
      try {
        g.lu.factor(g.A);
        r.set(g.lu.solve(r));
        this.linStats.frontal++;
        return;
      } catch (e) {
        if (!(e instanceof FrontalPivotError)) throw e;
        this.linStats.fallback++;
      }
    }
    this.linStats.thomas++;
    solveBlockTridiagonal(this.n, this.nv, A, B, C, r);
  }

  private rhs(u: Float64Array, out: Float64Array): void {
    this.rhsCalls++;
    this.sys.rhs(u, out);
  }

  /** J = d rhs / du as blocks (A sub, B diag, C super), from f0 = rhs(u). */
  private jacobian(u: Float64Array): void {
    const { n, nv, A, B, C, f0, f1, up, sc } = this;
    const eps = this.opts.fdEps ?? 1e-7, fdFloor = this.opts.fdFloor ?? 1;
    A.fill(0); B.fill(0); C.fill(0);
    const h = new Float64Array(n);
    const groups = this.sys.varGroups ?? Array.from({ length: nv }, (_, v) => [v]);
    const allRows = Array.from({ length: nv }, (_, r) => r);
    const rowsOf = this.rowsOf ??= Array.from({ length: nv }, (_, v) => this.sys.varRows?.(v) ?? allRows);
    const hv = new Float64Array(n * nv);
    for (let color = 0; color < 3; color++) {
      for (const grp of groups) {
        up.set(u);
        for (let i = color; i < n; i += 3) for (const v of grp) {
          const k = i * nv + v;
          hv[k] = eps * Math.max(Math.abs(u[k]), fdFloor * sc[v]);
          up[k] += hv[k];
        }
        this.rhs(up, f1);
        for (let i = color; i < n; i += 3) {
          // Column (i, v) affects rows of cells i-1, i, i+1 (and, within a cell, rowsOf[v]).
          for (let j = Math.max(0, i - 1); j <= Math.min(n - 1, i + 1); j++) {
            const blk = j === i ? B : j === i - 1 ? C : A; // row cell j, column cell i
            const bi = j * nv * nv;
            for (const v of grp) { const hk = hv[i * nv + v]; for (const r of rowsOf[v]) blk[bi + r * nv + v] = (f1[j * nv + r] - f0[j * nv + r]) / hk; }
          }
        }
      }
    }
    void h;
  }

  /** One backward-Euler step of size dt from u (updated in place on success). With a constraint,
   * its parameter is solved for too (restored on failure). */
  step(u: Float64Array, dt: number, con?: Constraint1D): StepStats {
    const { n, nv, B, f0, res, sc } = this;
    const N = n * nv;
    const uOld = Float64Array.from(u);
    const work = Float64Array.from(u);
    const lam0 = con?.get() ?? 0;
    let lam = lam0;
    const tol = this.opts.newtonTol ?? 1e-8;
    // Steady Newton (dt -> infinity, continuation): the 50% update damping makes far starts converge
    // linearly, so allow more iterations than a pseudo-time step needs.
    const maxNewton = dt >= 1e20 ? (this.opts.maxNewtonSteady ?? 4 * (this.opts.maxNewton ?? 12)) : (this.opts.maxNewton ?? 12);
    let residual = Infinity;
    const fl = con ? new Float64Array(N) : undefined;
    // Linear solve J x = r (blocks overwritten). With equilibrate: (D^-1 J D) y = D^-1 r, x = D y, D = diag(scale):
    // entries become dimensionless, so partial pivoting compares like with like across variables of very different size.
    const lin = (A: Float64Array, Bm: Float64Array, C: Float64Array, r: Float64Array) => {
      if (!this.opts.equilibrate) { this.linSolve(A, Bm, C, r); return; }
      const bs2 = nv * nv;
      for (const M of [A, Bm, C]) for (let i = 0; i < n; i++) for (let a = 0; a < nv; a++) for (let c = 0; c < nv; c++) M[i * bs2 + a * nv + c] *= sc[c] / sc[a];
      for (let k = 0; k < N; k++) r[k] /= sc[k % nv];
      this.linSolve(A, Bm, C, r);
      for (let k = 0; k < N; k++) r[k] *= sc[k % nv];
    };
    for (let it = 0; it < maxNewton; it++) {
      this.rhs(work, f0);
      // G(u) = (u - uOld)/dt - rhs(u); J_G = I/dt - J_rhs
      for (let k = 0; k < N; k++) res[k] = -((work[k] - uOld[k]) / dt - f0[k]);
      if (con && fl) {
        const hl = 1e-6 * Math.max(1, Math.abs(lam));
        con.set(lam + hl); this.rhs(work, fl); con.set(lam);
        for (let k = 0; k < N; k++) fl[k] = (fl[k] - f0[k]) / hl;
      }
      this.jacobian(work);
      const bs = nv * nv;
      for (let blk = 0; blk < n * bs; blk++) { this.A[blk] = -this.A[blk]; this.C[blk] = -this.C[blk]; B[blk] = -B[blk]; }
      for (let i = 0; i < n; i++) for (let v = 0; v < nv; v++) B[i * bs + v * nv + v] += 1 / dt;
      let dLam = 0, cRes = 0;
      if (con && fl) {
        const A2 = Float64Array.from(this.A), B2 = Float64Array.from(B), C2 = Float64Array.from(this.C);
        lin(this.A, B, this.C, res); // a = J_G^-1 (-G)
        lin(A2, B2, C2, fl); // b = J_G^-1 f_lambda;  du = a + b dLam
        // c_u . x by a directional finite difference
        const c0 = con.residual(work);
        const dirDeriv = (x: Float64Array) => {
          let m = 0;
          for (let k = 0; k < N; k++) m = Math.max(m, Math.abs(x[k]) / Math.max(Math.abs(work[k]), sc[k % nv]));
          const e = m > 0 ? 1e-6 / m : 0;
          if (e === 0) return 0;
          const w = Float64Array.from(work);
          for (let k = 0; k < N; k++) w[k] += e * x[k];
          return (con.residual(w) - c0) / e;
        };
        const ca = dirDeriv(res), cb = dirDeriv(fl);
        // lambda relaxes in pseudo-time, implicitly: G_l = (lam - lam0)/dt - c(u)/tau = 0. Small dt:
        // a gentle controller; dt >> tau: the hard constraint c = 0 (steady state needs c = 0 either way).
        const tau = con.tau ?? 1e-3;
        const Gl = (lam - lam0) / dt - c0 / tau;
        // |c| when the constraint is hard (tau << dt), the lambda increment when it is soft.
        cRes = Math.abs(Gl) * Math.min(dt, tau);
        if (process.env.DBG_CON) console.log(`con it=${it} dt=${dt.toExponential(1)} lam=${lam.toFixed(4)} c0=${c0.toExponential(2)} ca=${ca.toExponential(2)} cb=${cb.toExponential(2)}`);
        const den = 1 / dt - cb / tau;
        // Pseudo-time (soft) constraint: den > 0 keeps the lambda relaxation stable. Hard constraint
        // (tau << dt, i.e. Newton on the steady bordered system): any finite non-zero den -- on a
        // branch where d(front)/d(c_z) < 0 the steady sensitivity c_b changes sign, and that is
        // exactly where continuation is needed.
        const hard = tau < 1e-3 * dt;
        if (!Number.isFinite(ca) || !Number.isFinite(cb) || !Number.isFinite(den) || (hard ? den === 0 : !(den > 0))) break;
        const lim = con.maxStep ?? 0.5;
        dLam = Math.max(-lim, Math.min(lim, (-Gl + ca / tau) / den));
        // Bound the parameter's total change within one step (the state follows on its own time).
        const cap = con.maxStepChange ?? 0.05;
        dLam = Math.max(lam0 - cap - lam, Math.min(lam0 + cap - lam, dLam));
        for (let k = 0; k < N; k++) res[k] += fl[k] * dLam;
      } else {
        lin(this.A, B, this.C, res);
      }
      let upd = 0, bad = false;
      for (let k = 0; k < N; k++) {
        if (!Number.isFinite(res[k])) { bad = true; break; }
        upd = Math.max(upd, Math.abs(res[k]) / Math.max(Math.abs(work[k]), sc[k % nv]));
      }
      if (bad) break;
      if (globalThis.process?.env?.DBG_NEWTON) {
        let km = 0, mm = 0;
        for (let k = 0; k < N; k++) { const r = Math.abs(res[k]) / Math.max(Math.abs(work[k]), sc[k % nv]); if (r > mm) { mm = r; km = k; } }
        console.log(`newton it ${it} dt ${dt.toExponential(1)} upd ${upd.toExponential(2)} at cell ${Math.floor(km / nv)} var ${km % nv} u ${work[km].toExponential(3)} du ${res[km].toExponential(3)}`);
      }
      // Damp large updates (at most 50% relative change per iteration).
      const damp = upd > 0.5 ? 0.5 / upd : 1;
      for (let k = 0; k < N; k++) work[k] += damp * res[k];
      this.sys.project?.(work);
      if (con) { lam += damp * dLam; con.set(lam); }
      residual = upd;
      if (upd < tol && (!con || (Math.abs(damp * dLam) < tol * Math.max(1, Math.abs(lam)) && cRes < 1e-6 * Math.max(1, Math.abs(lam))))) {
        // The growth limit guards pseudo-time steps; a steady Newton solve (dt -> infinity, e.g.
        // continuation in a parameter) is meant to move the state and keeps only `admissible`.
        const g = dt < 1e20 ? this.opts.stepGrowth : undefined;
        if (g) {
          for (let i = 0; i < n; i++) for (const v of g.vars) {
            const k = i * nv + v, f = sc[v];
            const a = Math.max(Math.abs(uOld[k]), f), b = Math.max(Math.abs(work[k]), f);
            if (b > g.factor * a || a > g.factor * b) { if (globalThis.process?.env?.DBG_NEWTON) console.log(`reject: growth cell ${i} var ${v} ${a.toExponential(3)} -> ${b.toExponential(3)}`); u.set(uOld); con?.set(lam0); return { dt, newtonIterations: maxNewton, converged: false, residual }; }
          }
        }
        if (this.opts.admissible && !this.opts.admissible(work, uOld)) { if (globalThis.process?.env?.DBG_NEWTON) console.log("reject: admissible"); u.set(uOld); con?.set(lam0); return { dt, newtonIterations: maxNewton, converged: false, residual }; }
        u.set(work);
        return { dt, newtonIterations: it + 1, converged: true, residual };
      }
    }
    u.set(uOld);
    con?.set(lam0);
    return { dt, newtonIterations: maxNewton, converged: false, residual };
  }

  /** Steady-state residual: scaled max-norm of rhs(u) * tau (tau a time scale). */
  steadiness(u: Float64Array, tau = 1): number {
    this.rhs(u, this.f0);
    let m = 0;
    for (let k = 0; k < this.n * this.nv; k++) m = Math.max(m, (Math.abs(this.f0[k]) * tau) / Math.max(Math.abs(u[k]), this.sc[k % this.nv]));
    return m;
  }

  /** March toward steady state, growing dt while Newton converges quickly and cutting it on
   * failure. Stops when the steadiness (|du/dt| * tauSteady relative) is below `tol`, or after
   * maxSteps / tEnd. */
  solveSteady(
    u: Float64Array,
    o: { dt0: number; dtMax?: number; tol?: number; tauSteady?: number; maxSteps?: number; tEnd?: number; constraint?: Constraint1D; onStep?: (t: number, s: StepStats) => void; steadyDt?: number },
  ): { t: number; steps: number; steadiness: number; converged: boolean; by?: "rate" | "update" } {
    let dt = o.dt0, t = 0, steps = 0;
    const tau = o.tauSteady ?? 1;
    const tol = o.tol ?? 1e-6;
    const maxSteps = o.maxSteps ?? 10_000;
    // A constrained solve is converged only when c(u) = 0 too (a steady state off the constraint is not one).
    const measure = () => Math.max(this.steadiness(u, tau), o.constraint ? Math.abs(o.constraint.residual(u)) : 0);
    let st = measure();
    // steadyDt: also steady when a step of at least steadyDt converges at its FIRST Newton iteration (the implicit step
    // with dt -> large leaves the state where it is to newtonTol: a fixed point of the discrete steady equations). The
    // rate norm |du/dt| tau / u alone cannot certify that on stiff, tiny cells: there a state within 1e-9 of the fixed
    // point in flux terms still shows a rate x tau of ~1e-3 (2026-11-28, 0.02 mm near-target cells).
    let byUpdate = false;
    while (steps < maxSteps && st > tol && !byUpdate && (o.tEnd === undefined || t < o.tEnd)) {
      // Time-accurate use (tEnd): land exactly on tEnd instead of overshooting by up to one step.
      const h = o.tEnd !== undefined ? Math.min(dt, o.tEnd - t) : dt;
      const s = this.step(u, h, o.constraint);
      steps++;
      if (s.converged) {
        t += h;
        o.onStep?.(t, s);
        // Fast Newton: double. Moderate Newton (stiff but converging, e.g. a recombining cold end
        // while a detachment front migrates): still grow, gently; failures cut by 4x anyway.
        if (s.newtonIterations <= 4) dt = Math.min(dt * 2, o.dtMax ?? 1e12);
        else if (s.newtonIterations <= 7) dt = Math.min(dt * 1.25, o.dtMax ?? 1e12);
        st = measure();
        if (o.steadyDt !== undefined && o.tEnd === undefined && h >= o.steadyDt && s.newtonIterations === 1) byUpdate = true;
      } else {
        dt *= 0.25;
        if (dt < o.dt0 * 1e-8) break;
      }
    }
    return { t, steps, steadiness: st, converged: st <= tol || byUpdate, by: st <= tol ? "rate" : byUpdate ? "update" : undefined };
  }
}
