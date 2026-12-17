import { describe, expect, it } from "vitest";
import { Implicit1D, solveBlockTridiagonal } from "../../src/numeric/implicit1d";

describe("solveBlockTridiagonal", () => {
  it("matches a dense solve on a random diagonally-weighted system", () => {
    const n = 7, nv = 3, N = n * nv, bs = nv * nv;
    let s = 7;
    const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647) - 0.5;
    const A = new Float64Array(n * bs).map(rnd), B = new Float64Array(n * bs).map(rnd), C = new Float64Array(n * bs).map(rnd);
    for (let i = 0; i < n; i++) for (let v = 0; v < nv; v++) B[i * bs + v * nv + v] += 3;
    const dense = new Float64Array(N * N);
    for (let i = 0; i < n; i++) for (let r = 0; r < nv; r++) for (let c = 0; c < nv; c++) {
      const row = i * nv + r;
      dense[row * N + i * nv + c] = B[i * bs + r * nv + c];
      if (i > 0) dense[row * N + (i - 1) * nv + c] = A[i * bs + r * nv + c];
      if (i < n - 1) dense[row * N + (i + 1) * nv + c] = C[i * bs + r * nv + c];
    }
    const x = Float64Array.from({ length: N }, rnd);
    const d = new Float64Array(N);
    for (let r = 0; r < N; r++) { let acc = 0; for (let c = 0; c < N; c++) acc += dense[r * N + c] * x[c]; d[r] = acc; }
    solveBlockTridiagonal(n, nv, A, B, C, d);
    for (let k = 0; k < N; k++) expect(d[k]).toBeCloseTo(x[k], 11);
  });
});

/** Spitzer conduction along a field line: dT/dt = d/ds(kappa0 T^2.5 dT/ds) / c, flux q0 into
 * s = 0, T = Tt at s = L. Steady state: T^3.5 = Tt^3.5 + 3.5 q0 (L - s) / kappa0. */
function conduction(n: number) {
  const L = 100, q0 = 1e9, k0 = 2390, Tt = 5, c = 48; // c = 3 n e for n = 1e20 (J m^-3 eV^-1)
  const ds = L / n;
  const sys = {
    nCells: n, nVars: 1, scale: [10],
    rhs(u: Float64Array, out: Float64Array) {
      const flux = (i: number) => { // flux at face between cell i-1 and i (i = 0..n)
        if (i === 0) return q0;
        if (i === n) { const Tf = Tt, Tc = u[n - 1]; return -k0 * (((Tf ** 3.5) - (Tc ** 3.5)) / 3.5) / (ds / 2); }
        return -k0 * ((u[i] ** 3.5 - u[i - 1] ** 3.5) / 3.5) / ds; // Kirchhoff transform: exact flux form
      };
      for (let i = 0; i < n; i++) out[i] = -(flux(i + 1) - flux(i)) / ds / c;
    },
    project(u: Float64Array) { for (let i = 0; i < n; i++) u[i] = Math.max(u[i], 0.1); },
  };
  const u = new Float64Array(n).fill(Tt);
  const solver = new Implicit1D(sys);
  const res = solver.solveSteady(u, { dt0: 1e-6, tol: 1e-7, tauSteady: 1, maxSteps: 2000 });
  let err = 0;
  for (let i = 0; i < n; i++) {
    const s = (i + 0.5) * ds;
    const exact = (Tt ** 3.5 + (3.5 * q0 * (L - s)) / k0) ** (2 / 7);
    err = Math.max(err, Math.abs(u[i] - exact) / exact);
  }
  return { err, res, Tu: u[0] };
}

describe("Implicit1D", () => {
  it("drives nonlinear Spitzer conduction to the analytic conduction-limited profile", () => {
    const { err, res } = conduction(64);
    expect(res.converged).toBe(true);
    // With the Kirchhoff-form flux the steady profile is exact at cell centres up to the
    // half-cell boundary treatment; the discrete solution matches to round-off.
    expect(err).toBeLessThan(1e-8);
  });
});
