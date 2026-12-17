// Energy solve with the GPU doing the linear algebra: each pass the CPU forms the exact f64 residual
// of the non-linear (limited) discrete equations, r = b + C(theta) - A theta (C: van Leer deferred
// correction), and the GPU returns an approximate correction from the upwind operator (BiCGStab +
// multigrid, f32). Deferred correction and mixed-precision refinement are the same loop, so the
// converged answer is the f64 solution of the second-order scheme; f32 only sets how much each pass
// gains. Each inner solve only needs to beat the deferred-correction contraction (~0.6 per pass on
// the Qu & Mudawar cell), so the default inner tolerance is loose (0.1): same pass count, half the
// GPU work of 1e-3. (Anderson acceleration of the pass loop was tried, depth 3-10: it stagnates,
// likely from the limiter's non-smoothness plus the inexact inner solves.)

import { applyEnergy, solveEnergy, vanLeerCorrection, type EnergyOperator, type EnergyResult } from "./energy.js";
import { GpuStencilSolver } from "../stencil/gpuStencil.js";
import { buildMg, strengthSemi } from "../stencil/mg.js";

export interface GpuEnergyOptions {
  scheme?: "upwind" | "vanleer";
  /** Stop when ||r|| / ||b|| and the relative change of T are both below these. */
  tol?: number;
  changeTol?: number;
  maxPasses?: number;
  /** Relative tolerance of each f32 inner solve. */
  innerTol?: number;
  initial?: Float64Array;
  smoother?: "rbgs" | "zline";
  /** Switch to Jacobian-free Newton-Krylov if the deferred correction stalls (default true). */
  newton?: boolean;
  /** Under-relaxation of each deferred-correction update (default 1). */
  relax?: number;
}

export class GpuEnergy {
  readonly op: EnergyOperator;
  readonly solver: GpuStencilSolver;
  constructor(device: GPUDevice, op: EnergyOperator, smoother: "rbgs" | "zline" = "zline") {
    this.op = op;
    const mg = buildMg(op.level, { coarse: "series", semi: strengthSemi(0.25), coarsest: 64 });
    this.solver = new GpuStencilSolver(device, mg.levels, { smoother });
  }

  async solve(opts: GpuEnergyOptions = {}): Promise<EnergyResult & { residual: number; ms: number; gpuMs: number; history: number[]; stalledAt: number; newtonSteps: number }> {
    const t0 = performance.now();
    if (this.op.periodic) {
      // Streamwise-periodic temperature (rise per period, floating level): the f64 CPU solve.
      const r = solveEnergy(this.op, { scheme: opts.scheme, initial: opts.initial, tol: Math.min(opts.changeTol ?? 1e-9, 1e-9) });
      return { ...r, residual: 0, ms: performance.now() - t0, gpuMs: 0, history: [], stalledAt: -1, newtonSteps: 0 };
    }
    const op = this.op, L = op.level;
    const n = L.nx * L.ny * L.nz;
    const ones = new Float64Array(n).fill(1), rowSum = new Float64Array(n);
    applyEnergy(L, ones, rowSum);
    const b0 = new Float64Array(n);
    let bn = 0;
    for (let c = 0; c < n; c++) {
      b0[c] = op.b[c]! - op.Tin * rowSum[c]!;
      bn += b0[c]! ** 2;
    }
    bn = Math.sqrt(bn) || 1;
    const theta = new Float64Array(n);
    if (opts.initial) for (let c = 0; c < n; c++) theta[c] = opts.initial[c]! - op.Tin;
    const corr = new Float64Array(n), Ax = new Float64Array(n), rhs = new Float32Array(n);
    const its: number[] = [], history: number[] = [];
    const vl = (opts.scheme ?? "vanleer") === "vanleer";
    let rel = Infinity, change = Infinity, pass = 0, gpuMs = 0;
    const maxPasses = opts.maxPasses ?? 200;
    // Stall detection for limiter freezing: no halving of the residual over `freezeAfter` passes.
    const stallAfter = 15;
    let best = Infinity, bestAt = 0, stalled = false, stalledAt = -1, newtonSteps = 0;
    for (; pass < maxPasses; pass++) {
      if (vl) vanLeerCorrection(L, theta, corr);
      applyEnergy(L, theta, Ax);
      let rn = 0, rmax = 0;
      for (let c = 0; c < n; c++) {
        const r = b0[c]! + corr[c]! - Ax[c]!;
        Ax[c] = r;
        rn += r * r;
        rmax = Math.max(rmax, Math.abs(r));
      }
      rel = Math.sqrt(rn) / bn;
      history.push(rel);
      if (rel < (opts.tol ?? 1e-10) && change < (opts.changeTol ?? 1e-9)) break;
      if (rmax === 0) break;
      if (vl && opts.newton !== false) {
        if (rel < 0.5 * best) { best = rel; bestAt = pass; }
        else if (pass - bestAt >= stallAfter) { stalled = true; stalledAt = pass; break; }
      }
      for (let c = 0; c < n; c++) rhs[c] = Ax[c]! / rmax;
      const tg = performance.now();
      const res = await this.solver.solve(rhs, "bicgstab", opts.innerTol ?? 1e-1);
      gpuMs += performance.now() - tg;
      its.push(res.iterations);
      let dmax = 0, tmax = 0;
      const om = opts.relax ?? 1;
      for (let c = 0; c < n; c++) {
        const d = om * rmax * res.x[c]!;
        theta[c] += d;
        dmax = Math.max(dmax, Math.abs(d));
        tmax = Math.max(tmax, Math.abs(theta[c]!));
      }
      change = tmax > 0 ? dmax / tmax : 0;
    }
    if (stalled) {
      // Plain deferred correction stalled (on recirculating flows the limited correction has an
      // oscillating unstable mode and a slow one). Jacobian-free Newton-Krylov (Knoll & Keyes 2004):
      // F(theta) = b0 + C(theta) - A theta; each Newton step solves J delta = F with restarted
      // flexible GMRES, J v = A v - (C(theta + eps v) - C(theta)) / eps (van Leer is piecewise smooth
      // and homogeneous of degree 1, so the difference quotient is well behaved), right-preconditioned
      // by the GPU upwind solve. The f64 residual is always the true nonlinear one.
      const m = 20, tol = opts.tol ?? 1e-10;
      const V = Array.from({ length: m + 1 }, () => new Float64Array(n)), Z = Array.from({ length: m }, () => new Float64Array(n));
      const H = Array.from({ length: m + 1 }, () => new Float64Array(m)), cs = new Float64Array(m), sn = new Float64Array(m), gv = new Float64Array(m + 1);
      const dot = (x: Float64Array, y: Float64Array) => { let q = 0; for (let c = 0; c < n; c++) q += x[c]! * y[c]!; return q; };
      const C0 = new Float64Array(n), Cp = new Float64Array(n), tp = new Float64Array(n), Av = new Float64Array(n);
      let tn = 0;
      const Jv = (v: Float64Array, y: Float64Array) => {
        const vn = Math.sqrt(dot(v, v)) || 1;
        const eps = 1e-7 * Math.max(1, Math.sqrt(tn / n)) / (vn / Math.sqrt(n));
        for (let c = 0; c < n; c++) tp[c] = theta[c]! + eps * v[c]!;
        vanLeerCorrection(L, tp, Cp);
        applyEnergy(L, v, Av);
        for (let c = 0; c < n; c++) y[c] = Av[c]! - (Cp[c]! - C0[c]!) / eps;
      };
      while (pass < maxPasses) {
        vanLeerCorrection(L, theta, C0);
        applyEnergy(L, theta, Av);
        tn = dot(theta, theta);
        for (let c = 0; c < n; c++) V[0]![c] = b0[c]! + C0[c]! - Av[c]!;
        const beta = Math.sqrt(dot(V[0]!, V[0]!));
        rel = beta / bn;
        history.push(rel);
        if (rel < tol) break;
        for (let c = 0; c < n; c++) V[0]![c] /= beta;
        gv.fill(0);
        gv[0] = beta;
        // Inexact Newton forcing: reduce the linear residual by 1e-2 (or to the final tolerance).
        const lin = Math.max(1e-2 * beta, 0.5 * tol * bn);
        let j = 0;
        for (; j < m && pass < maxPasses; j++, pass++) {
          let vmax = 0;
          for (let c = 0; c < n; c++) vmax = Math.max(vmax, Math.abs(V[j]![c]!));
          for (let c = 0; c < n; c++) rhs[c] = V[j]![c]! / vmax;
          const tg = performance.now();
          const res = await this.solver.solve(rhs, "bicgstab", opts.innerTol ?? 1e-1);
          gpuMs += performance.now() - tg;
          its.push(res.iterations);
          const z = Z[j]!;
          for (let c = 0; c < n; c++) z[c] = vmax * res.x[c]!;
          const w = V[j + 1]!;
          Jv(z, w);
          for (let i = 0; i <= j; i++) {
            const h = dot(w, V[i]!);
            H[i]![j] = h;
            for (let c = 0; c < n; c++) w[c] -= h * V[i]![c]!;
          }
          const hn = Math.sqrt(dot(w, w));
          H[j + 1]![j] = hn;
          if (hn > 0) for (let c = 0; c < n; c++) w[c] /= hn;
          for (let i = 0; i < j; i++) {
            const t = cs[i]! * H[i]![j]! + sn[i]! * H[i + 1]![j]!;
            H[i + 1]![j] = -sn[i]! * H[i]![j]! + cs[i]! * H[i + 1]![j]!;
            H[i]![j] = t;
          }
          const d = Math.hypot(H[j]![j]!, H[j + 1]![j]!);
          cs[j] = H[j]![j]! / d;
          sn[j] = H[j + 1]![j]! / d;
          H[j]![j] = d;
          H[j + 1]![j] = 0;
          gv[j + 1] = -sn[j]! * gv[j]!;
          gv[j] = cs[j]! * gv[j]!;
          if (Math.abs(gv[j + 1]!) < lin || hn === 0) { j++; pass++; break; }
        }
        const y = new Float64Array(j);
        for (let i = j - 1; i >= 0; i--) {
          let v = gv[i]!;
          for (let k = i + 1; k < j; k++) v -= H[i]![k]! * y[k]!;
          y[i] = v / H[i]![i]!;
        }
        // Backtracking: accept the step (or a halved one) only if the nonlinear residual drops; the
        // limiter's kinks at local extrema make the Jacobian discontinuous near convergence.
        const delta = Av;
        for (let c = 0; c < n; c++) {
          let d = 0;
          for (let i = 0; i < j; i++) d += y[i]! * Z[i]![c]!;
          delta[c] = d;
        }
        let lam = 1, accepted = false;
        for (let tries = 0; tries < 4; tries++, lam *= 0.5) {
          for (let c = 0; c < n; c++) tp[c] = theta[c]! + lam * delta[c]!;
          vanLeerCorrection(L, tp, Cp);
          applyEnergy(L, tp, corr);
          let fn = 0;
          for (let c = 0; c < n; c++) { const r = b0[c]! + Cp[c]! - corr[c]!; fn += r * r; }
          if (Math.sqrt(fn) < beta) { accepted = true; break; }
        }
        if (!accepted) break;
        let dmax = 0, tmax = 0;
        for (let c = 0; c < n; c++) {
          const d = lam * delta[c]!;
          theta[c] = tp[c]!;
          dmax = Math.max(dmax, Math.abs(d));
          tmax = Math.max(tmax, Math.abs(theta[c]!));
        }
        change = tmax > 0 ? dmax / tmax : 0;
        newtonSteps++;
      }
    }
    const T = new Float64Array(n);
    for (let c = 0; c < n; c++) T[c] = theta[c]! + op.Tin;
    return { T, outer: pass, change, linearIterations: its, residual: rel, ms: performance.now() - t0, gpuMs, history, stalledAt, newtonSteps };
  }
}
