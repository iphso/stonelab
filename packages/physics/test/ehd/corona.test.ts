/** The Python suite's exact-solution checks (tests/test_ehd.py), on the port. */
import { describe, expect, it } from "vitest";
import { AxiElectrostatics, AxiGrid, coaxialLaplace, gradedFaces, peekOnsetField, rodSdf } from "../../src/ehd/electrostatics";
import { solveCorona } from "../../src/ehd/corona";

const R = 0.1, R0 = 5e-4, MU = 2.0e-4, LZ = 0.02;
const EPS0 = 8.8541878128e-12;

function coax(V: number, hCoarse = 2.5e-4) {
  const rf = gradedFaces(0, R, [R0], R0 / 20, hCoarse, 1.1);
  const g = new AxiGrid(rf, Float64Array.from([0, LZ / 2, LZ]));
  const es = new AxiElectrostatics(g, [{ name: "rod", sdf: rodSdf(R0), potential: V, emits: true, onsetField: peekOnsetField(R0) }]);
  return { g, es };
}

/** ehd.coaxial_kaptsov: current per length whose field profile integrates to V. */
function coaxialKaptsov(V: number, r0: number, Rt: number, Eon: number, mu: number, n = 4000) {
  const r = Array.from({ length: n }, (_, k) => r0 * (Rt / r0) ** (k / (n - 1)));
  const E = (IL: number) => r.map(x => Math.sqrt((r0 * Eon / x) ** 2 + IL / (2 * Math.PI * EPS0 * mu) * (1 - (r0 / x) ** 2)));
  const gap = (IL: number) => { const e = E(IL); let s = 0; for (let k = 1; k < n; k++) s += 0.5 * (e[k] + e[k - 1]) * (r[k] - r[k - 1]); return s - V; };
  let lo = 0, hi = 1e-9;
  while (gap(hi) < 0) hi *= 4;
  for (let k = 0; k < 200; k++) { const m = 0.5 * (lo + hi); if (gap(m) < 0) lo = m; else hi = m; }
  const IL = 0.5 * (lo + hi);
  return { IL, r, E: E(IL) };
}
const interp = (x: number, xs: number[], ys: number[]) => { let k = 1; while (k < xs.length - 1 && xs[k] < x) k++; const t = (x - xs[k - 1]) / (xs[k] - xs[k - 1]); return ys[k - 1] + t * (ys[k] - ys[k - 1]); };

describe("electrostatics", () => {
  it("Laplace matches the logarithmic coaxial profile", async () => {
    const { g, es } = coax(30e3, 2e-3);
    const phi = es.solve();
    for (let i = 0; i < g.nr; i++) if (g.rc[i] > R0) expect(Math.abs(phi[i * g.nz] - coaxialLaplace(g.rc[i], 30e3, R0, R))).toBeLessThan(1e-6 * 30e3);
    for (const E of es.linkFields(phi).Ecut) expect(E).toBeCloseTo(30e3 / (R0 * Math.log(R / R0)), -1);
  });
});

describe("Kaptsov corona", () => {
  for (const V of [25e3, 30e3, 40e3]) {
    it(`coaxial corona at ${V / 1e3} kV matches the exact solution`, async () => {
      const { g, es } = coax(V);
      const sol = await solveCorona(es, MU, +1, { Dion: 0 });
      expect(sol.converged).toBe(true);
      const ex = coaxialKaptsov(V, R0, R, peekOnsetField(R0), MU);
      expect(sol.currentWall / LZ / ex.IL - 1).toBeLessThan(5e-3);
      expect(Math.abs(sol.currentWall / LZ / ex.IL - 1)).toBeLessThan(5e-3);
      expect(Math.abs(sol.Er[(g.nr - 1) * g.nz] / interp(g.rc[g.nr - 1], ex.r, ex.E) - 1)).toBeLessThan(5e-3);
      expect(Math.abs(sol.currentEmitted / sol.currentWall - 1)).toBeLessThan(5e-3);
      for (const x of sol.surfaceFieldRatio) expect(Math.abs(x - 1)).toBeLessThan(1e-3);
    }, 120_000);
  }
  it("carries no current below onset", async () => {
    const Von = peekOnsetField(R0) * R0 * Math.log(R / R0);
    const { es } = coax(0.95 * Von);
    const sol = await solveCorona(es, MU, +1);
    expect(sol.currentWall).toBe(0);
    for (const x of sol.rhoIon) expect(x).toBe(0);
  });
  it("negative corona is the mirror image", async () => {
    const sp = await solveCorona(coax(30e3).es, MU, +1), sn = await solveCorona(coax(-30e3).es, MU, -1);
    expect(Math.abs(sn.currentWall / -sp.currentWall - 1)).toBeLessThan(1e-6);
  }, 120_000);
});
