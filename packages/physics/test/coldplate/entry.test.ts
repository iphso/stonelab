/**
 * Entry-region rungs (f64 CPU reference):
 *   rung 4  thermal entry between parallel plates (Graetz, hydrodynamically developed), local Nu_x
 *           against an independent implicit marching solution (4000 points across, no axial
 *           conduction; it reproduces Nu_inf = 7.5407);
 *   rung 6  hydrodynamically developing flow between plates from a uniform inlet, Re_Dh 1000:
 *           fully developed gradient and the entrance excess K(inf) vs Shah & London 0.674, and the
 *           fully developed pressure line meeting the outlet pressure (this caught a double-counted
 *           outlet momentum flux that added rho u^2 / 2 to every pressure drop).
 * Recorded 2026-11-24: Graetz m 16 / 32 within 1.0% / 0.34% at x* = 0.001-0.1; K(inf) 0.585 / 0.678.
 */
import { describe, expect, it } from "vitest";
import { assembleEnergy, solveEnergy } from "../../src/coldplate/energy";
import { FlowSolver } from "../../src/coldplate/flow";
import { Grid3, axisFaces, uniformFaces } from "../../src/coldplate/grid";

/** Graetz reference: local Nu_x at x* = x / (Dh Pe), parallel plates, walls at fixed T. */
function reference(xs: number[]): number[] {
  const N = 4000, H = 1, U = 1, alpha = 1; // nondimensional; Pe = U Dh / alpha with Dh = 2
  const Pe = (U * 2 * H) / alpha;
  const dy = H / N;
  const y = Array.from({ length: N }, (_, j) => (j + 0.5) * dy);
  const u = y.map((v) => 6 * U * v * (H - v) / H ** 2);
  let T = new Float64Array(N); // T_in = 0, wall = 1
  const out: number[] = [];
  let x = 0;
  const targets = xs.map((xstar) => xstar * 2 * H * Pe);
  let ti = 0;
  const Tb = (T: Float64Array) => { let a = 0, b = 0; for (let j = 0; j < N; j++) { a += u[j]! * T[j]!; b += u[j]!; } return a / b; };
  // Crank-Nicolson-free backward Euler with geometric x steps from 1e-9.
  let dx = 1e-7 * 2 * H * Pe;
  const lo = new Float64Array(N), di = new Float64Array(N), up = new Float64Array(N), rhs = new Float64Array(N);
  while (ti < targets.length) {
    const step = Math.min(dx, targets[ti]! - x);
    // u T_x = alpha T_yy : (u/step) (T - Told) = alpha (T_{j+1} - 2T_j + T_{j-1}) / dy^2, walls at y=0, H (T=1).
    for (let j = 0; j < N; j++) {
      const c = alpha / dy ** 2;
      const a = u[j]! / step;
      lo[j] = j > 0 ? -c : 0; up[j] = j < N - 1 ? -c : 0;
      di[j] = a + (j > 0 ? c : 2 * c) + (j < N - 1 ? c : 2 * c);
      rhs[j] = a * T[j]! + (j === 0 ? 2 * c : 0) + (j === N - 1 ? 2 * c : 0);
    }
    for (let j = 1; j < N; j++) { const m = lo[j]! / di[j - 1]!; di[j] -= m * up[j - 1]!; rhs[j] -= m * rhs[j - 1]!; }
    const Tn = new Float64Array(N);
    Tn[N - 1] = rhs[N - 1]! / di[N - 1]!;
    for (let j = N - 2; j >= 0; j--) Tn[j] = (rhs[j]! - up[j]! * Tn[j + 1]!) / di[j]!;
    T = Tn; x += step; dx *= 1.02;
    if (Math.abs(x - targets[ti]!) < 1e-12 * targets[ti]!) {
      // wall flux from both walls (second-order one-sided), Nu = q Dh / (k (Tw - Tb))
      const q = 2 * alpha * (8 * 1 - 9 * T[0]! + T[1]!) / (3 * dy); // both walls, symmetric
      out.push((q / 2) * 2 * H / (alpha * (1 - Tb(T))));
      ti++;
    }
  }
  return out;
}



describe("rung 4: thermal entry (Graetz)", () => {
  it("local Nu_x within 1.2% of the marching reference at x* = 0.001-0.1 (16 cells across)", () => {
    const xstars = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1];
    const ref = reference(xstars);
    expect(ref[ref.length - 1]!).toBeCloseTo(7.5407, 3);
    const H = 1, U = 1, Pe = 1e4, k = (2 * H) / Pe;
    const L = 0.12 * 2 * H * Pe;
    const grid = new Grid3(axisFaces([{ length: L, n: 60, cluster: "start", beta: 4 }]), axisFaces([{ length: H, n: 16, cluster: "both", beta: 1.5 }]), uniformFaces(0, 1, 1));
    const flow = new FlowSolver({ grid, fluid: new Uint8Array(grid.n).fill(1), rho: 1, mu: 0.01, boundaries: [
      { name: "in", side: "x-", kind: "inlet", velocity: (_x, y) => 6 * U * y * (H - y) },
      { name: "out", side: "x+", kind: "outlet" }, { name: "z-", side: "z-", kind: "symmetry" }, { name: "z+", side: "z+", kind: "symmetry" }] });
    // Momentum residual floor ~2e-8 here (x cells up to ~150 H long): 1e-7 is converged (Nu unchanged).
    expect(flow.solve({ tol: 1e-7, maxOuter: 3000 }).converged).toBe(true);
    const op = assembleEnergy({ conduction: { grid, mat: new Uint8Array(grid.n), materials: [{ name: "f", k }],
      boundaries: [{ name: "lo", side: "y-", kind: "temperature", T: 1 }, { name: "hi", side: "y+", kind: "temperature", T: 1 }] }, flow, cp: 1, Tin: 0 });
    const T = solveEnergy(op, { scheme: "vanleer" }).T;
    const u = flow.vel[0]!;
    const nuAt = (ii: number) => {
      let a = 0, b = 0, Q = 0;
      for (let j = 0; j < grid.ny; j++) { const uc = 0.5 * (u[ii + (grid.nx + 1) * j]! + u[ii + 1 + (grid.nx + 1) * j]!); a += uc * T[grid.idx(ii, j, 0)]! * grid.dy[j]!; b += uc * grid.dy[j]!; }
      for (let f = 0; f < op.cond.bCell.length; f++) { const c = op.cond.bCell[f]!; if (c % grid.nx === ii) Q += op.cond.bG[f]! * (op.cond.bT[f]! - T[c]!); }
      return ((Q / (2 * grid.dx[ii]!)) * 2 * H) / (k * (1 - a / b));
    };
    const errs = xstars.map((xs, n) => {
      const x = xs * 2 * H * Pe;
      let i = 0; while (grid.xc[i + 1]! < x) i++;
      const w = (x - grid.xc[i]!) / (grid.xc[i + 1]! - grid.xc[i]!);
      return ((1 - w) * nuAt(i) + w * nuAt(i + 1)) / ref[n]! - 1;
    });
    console.log(`Graetz Nu_x errors: ${errs.map((e) => (e * 100).toFixed(2) + "%").join(" ")}`);
    for (const e of errs) expect(Math.abs(e)).toBeLessThan(0.012);
  }, 300_000);
});

describe("rung 6: developing flow between plates", () => {
  it("K(inf) within 3% of 0.674 (32 cells across) and the fully developed line meets the outlet pressure", () => {
    const Re = 1000, Lp = 0.1, L = Lp * 2 * Re, mu = 2 / Re;
    const grid = new Grid3(axisFaces([{ length: L, n: 120, cluster: "start", beta: 3 }]), axisFaces([{ length: 1, n: 32, cluster: "both", beta: 1.5 }]), uniformFaces(0, 1, 1));
    const s = new FlowSolver({ grid, fluid: new Uint8Array(grid.n).fill(1), rho: 1, mu, boundaries: [
      { name: "in", side: "x-", kind: "inlet", velocity: 1 }, { name: "out", side: "x+", kind: "outlet", p: 0 },
      { name: "z-", side: "z-", kind: "symmetry" }, { name: "z+", side: "z+", kind: "symmetry" }] });
    expect(s.solve({ tol: 1e-9, maxOuter: 5000 }).converged).toBe(true);
    const pAt = (i: number) => { let a = 0; for (let j = 0; j < grid.ny; j++) a += s.p[grid.idx(i, j, 0)]! * grid.dy[j]!; return a; };
    const p0 = pAt(0) - ((pAt(1) - pAt(0)) * grid.xc[0]!) / (grid.xc[1]! - grid.xc[0]!);
    const K = p0 / 0.5 - 4 * 24 * Lp;
    const xs: number[] = [], ps: number[] = [];
    for (let i = 0; i < grid.nx - 3; i++) if (grid.xc[i]! > 0.6 * L) { xs.push(grid.xc[i]!); ps.push(pAt(i)); }
    const n = xs.length, mx = xs.reduce((a, b) => a + b) / n, mp = ps.reduce((a, b) => a + b) / n;
    let sxy = 0, sxx = 0;
    for (let i = 0; i < n; i++) { sxy += (xs[i]! - mx) * (ps[i]! - mp); sxx += (xs[i]! - mx) ** 2; }
    const lineAtOutlet = mp + (sxy / sxx) * (L - mx);
    console.log(`developing plates: K(inf) ${K.toFixed(4)} (0.674), fd slope ${(sxy / sxx).toFixed(6)} (${(-12 * mu).toFixed(6)}), line at outlet ${lineAtOutlet.toExponential(2)}`);
    expect(Math.abs(K / 0.674 - 1)).toBeLessThan(0.03);
    expect(Math.abs(lineAtOutlet)).toBeLessThan(0.01);
  }, 300_000);
});
