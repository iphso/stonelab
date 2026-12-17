import { describe, expect, it } from "vitest";
import {
  asymptotes, DuctSeries, evaluateChannel, FLUIDS, hartmannBraking, poiseuilleMean, q2dDuct, solveDuct, solveHeat,
} from "../../src/mhd/index.js";

const rel = (a: number, b: number) => Math.abs(a / b - 1);

describe("analytic series", () => {
  it("reduces to Poiseuille at Ha -> 0 and to Hartmann flow for a wide duct", () => {
    expect(rel(new DuctSeries(1e-4, 1, 0).meanVelocity(), poiseuilleMean(1))).toBeLessThan(1e-6);
    expect(rel(new DuctSeries(100, 200, 0.1).kp(), hartmannBraking(100, 0.1) / 1e4)).toBeLessThan(2e-3);
  });
});

describe("2-D duct solver vs Shercliff / Hunt series", () => {
  for (const Ha of [100, 1e4]) for (const c of [0, 0.01, Infinity]) {
    it(`Ha=${Ha} cH=${c}: k_p within 0.2 %, centreline profiles within 0.5 % of umax`, () => {
      const s = new DuctSeries(Ha, 1, c), r = solveDuct({ Ha, lambda: 1, cHartmann: c, cSide: 0 });
      expect(rel(r.kp, s.kp())).toBeLessThan(2e-3);
      const NX = r.x.length, NY = r.y.length, jc = (NY - 1) / 2, ic = (NX - 1) / 2;
      let e = 0, um = 0;
      for (let i = 0; i < NX; i++) { const a = s.at(r.x[i]!, 0).u; um = Math.max(um, a); e = Math.max(e, Math.abs(r.u[jc * NX + i]! - a)); }
      for (let j = 0; j < NY; j++) e = Math.max(e, Math.abs(r.u[j * NX + ic]! - s.at(0, r.y[j]!).u));
      expect(e / um).toBeLessThan(5e-3);
    });
  }
  it("full-domain and quarter-domain solves agree (asymmetric path)", () => {
    const q = solveDuct({ Ha: 500, lambda: 1, cHartmann: 0.05, cSide: 0.02 });
    const f = solveDuct({ Ha: 500, lambda: 1, cHartmann: 0.05, cSide: 0.02, fullDomain: true });
    expect(rel(q.kp, f.kp)).toBeLessThan(1e-3);
  });
  it("approaches the thin-wall asymptote c/(1 + c + 1/(3 lambda)) at Ha = 1e4", () => {
    expect(rel(solveDuct({ Ha: 1e4, lambda: 1, cHartmann: 1, cSide: 1 }).kp, asymptotes.thinWall(1, 1))).toBeLessThan(0.01);
  });
  it("runs well under a second at the default grid", () => {
    expect(solveDuct({ Ha: 1e4, lambda: 1, cHartmann: 0.05, cSide: 0.05 }).ms).toBeLessThan(800);
  });
});

describe("heat transfer", () => {
  it("Ha = 0 square duct: Nu_H1 = 3.608, Nu_H2 = 3.091 (Shah & London)", () => {
    const d = solveDuct({ Ha: 0, lambda: 1, cHartmann: 0, cSide: 0 });
    expect(Math.abs(solveHeat(d, { mode: "H1" }).Nu - 3.608)).toBeLessThan(0.01);
    expect(Math.abs(solveHeat(d, { mode: "flux", wallFlux: { left: 1, right: 1, top: 1, bottom: 1 } }).walls.left.nu - 3.091)).toBeLessThan(0.01);
  });
  it("tends to the slug-flow limit as Ha grows (insulating walls)", () => {
    const slug = 1 / poiseuilleMean(1);   // 4 (A/P)^2 / umean_Poiseuille, A/P = 1/2
    const nu = solveHeat(solveDuct({ Ha: 1e4, lambda: 1, cHartmann: 0, cSide: 0 }), { mode: "H1" }).Nu;
    expect(nu).toBeLessThan(slug);
    expect(rel(nu, slug)).toBeLessThan(0.03);
  });
});

describe("Q2D (SM82)", () => {
  it("matches Shercliff's k_p within 0.5 % at Ha >= 1000 (insulating walls)", () => {
    for (const Ha of [1000, 1e4]) expect(rel(q2dDuct({ Ha, lambda: 1, cHartmann: 0 }).kp, new DuctSeries(Ha, 1, 0).kp())).toBeLessThan(5e-3);
  });
});

describe("materials and channel front end", () => {
  it("has finite positive properties over each fluid's range", () => {
    for (const f of Object.values(FLUIDS)) for (const T of [f.range[0], 0.5 * (f.range[0] + f.range[1]), f.range[1]]) {
      for (const v of [f.rho(T), f.mu(T), f.sigma ? f.sigma(T) : 1, f.k(T), f.cp(T)]) expect(v).toBeGreaterThan(0);
    }
  });
  it("refuses FLiNaK without an explicit sigma", () => {
    expect(() => evaluateChannel({ fluid: "FLiNaK", T: 900, B: 1, a: 0.05, b: 0.05, walls: { cHartmann: 0, cSide: 0 }, velocity: 1 })).toThrow();
  });
  it("reproduces Smolentsev et al. 2015 Table I (A1 Ha=5000, A2 Ha=15000) within 0.2 %", () => {
    expect(rel(4 * solveDuct({ Ha: 5000, lambda: 1, cHartmann: 0, cSide: 0 }).umean, 7.902e-4)).toBeLessThan(2e-3);
    expect(rel(4 * solveDuct({ Ha: 15000, lambda: 1, cHartmann: 0.01, cSide: 0 }).umean, 2.425e-6)).toBeLessThan(2e-3);
  });
  it("PbLi in a 10 T field, 10 cm channel: Ha ~ 1e4 and dp/dz = k_p sigma U B^2", () => {
    const r = evaluateChannel({ fluid: "PbLi", T: 723, B: 10, a: 0.05, b: 0.05, walls: { thickness: 0.003, sigma: 1.0e6 }, velocity: 0.1 });
    expect(r.Ha).toBeGreaterThan(5e3);
    expect(r.Ha).toBeLessThan(2e4);
    expect(rel(r.dpdz, r.kp * r.props.sigma * 0.1 * 100)).toBeLessThan(1e-12);
  });
});
