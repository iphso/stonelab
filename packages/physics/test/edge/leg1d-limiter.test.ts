import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { HydrogenRates } from "../../src/atomic";
import { Leg1D, balanceProblems, limitedFlux } from "../../src/edge";
import { E_CHARGE, KAPPA_E0 } from "../../src/plasma";

const H = new HydrogenRates(JSON.parse(readFileSync(fileURLToPath(new URL("../plasma/fixtures/rates_deuterium.json", import.meta.url)), "utf8")));
const ME = 9.1093837e-31;

describe("parallel heat-flux limiter (off by default)", () => {
  it("limitedFlux: identity when off, q_SH when small, -> alpha q_FS (sign kept) when large", () => {
    expect(limitedFlux(5e8, 1e19, 100, ME, undefined)).toBe(5e8);
    expect(limitedFlux(-5e8, 1e19, 100, ME, 0)).toBe(-5e8);
    const qFS = 1e19 * E_CHARGE * 100 * Math.sqrt((E_CHARGE * 100) / ME);
    expect(limitedFlux(1e-6 * qFS, 1e19, 100, ME, 0.2) / (1e-6 * qFS)).toBeCloseTo(1, 5);
    expect(limitedFlux(1e6 * qFS, 1e19, 100, ME, 0.2) / (0.2 * qFS)).toBeCloseTo(1, 5);
    expect(limitedFlux(-1e6 * qFS, 1e19, 100, ME, 0.2) / (-0.2 * qFS)).toBeCloseTo(1, 5);
  });

  // Two-temperature leg where both species exceed their caps without a limiter.
  const base = { length: 120, nCells: 80, qUpstream: 1e9, nUpstream: 3e19, hydrogen: H, twoTemperature: true, sheathModel: "kinetic" as const, sheathFlux: "consistent" as const };
  const free = new Leg1D(base), lim = new Leg1D({ ...base, fluxLimiter: { electron: 0.15, ion: 0.5 } });
  const rf = free.solve(), rl = lim.solve();
  const df = free.diagnostics(), dl = lim.diagnostics();

  it("both legs converge and close their books", () => {
    expect(rf.converged).toBe(true);
    expect(rl.converged).toBe(true);
    expect(balanceProblems(dl)).toEqual([]);
    expect(Math.abs(dl.particleResidual)).toBeLessThan(1e-8);
    expect(Math.abs(dl.balance.residual) / dl.balance.in).toBeLessThan(1e-6);
  });
  it("the limited conducted flux stays below alpha q_FS on every face, and limiting heats upstream", () => {
    const P = lim.profile(), mi = lim.mi;
    for (let k = 1; k < lim.n; k++) {
      const dsc = lim.sc[k] - lim.sc[k - 1], n = 0.5 * (P.n[k - 1] + P.n[k]);
      const Te = 0.5 * (P.T[k - 1] + P.T[k]), Ti = 0.5 * (P.Ti[k - 1] + P.Ti[k]);
      const qe = limitedFlux((-KAPPA_E0 * (P.T[k] ** 3.5 - P.T[k - 1] ** 3.5)) / (3.5 * dsc), n, Te, ME, 0.15);
      const qi = limitedFlux((-60 * (P.Ti[k] ** 3.5 - P.Ti[k - 1] ** 3.5)) / (3.5 * dsc), n, Ti, mi, 0.5);
      expect(Math.abs(qe) / (n * E_CHARGE * Te * Math.sqrt((E_CHARGE * Te) / ME))).toBeLessThan(0.15);
      expect(Math.abs(qi) / (n * E_CHARGE * Ti * Math.sqrt((E_CHARGE * Ti) / mi))).toBeLessThan(0.5);
    }
    expect(P.Ti[0]).toBeGreaterThan(free.profile().Ti[0]);
    expect(dl.upstreamTemp).toBeGreaterThanOrEqual(df.upstreamTemp * 0.999);
  });
});

describe("charge-exchange loss bracket (default 1 = unchanged)", () => {
  const base = { length: 30, nCells: 80, qUpstream: 1e8, nUpstream: 5e19, hydrogen: H, twoTemperature: true, sheathModel: "kinetic" as const, sheathFlux: "consistent" as const };
  const ref = new Leg1D(base), one = new Leg1D({ ...base, cxLoss: { energy: 1, momentum: 1 } }), off = new Leg1D({ ...base, cxLoss: { energy: 0, momentum: 0 } });

  it("multiplier 1 is the default; 0 removes exactly the CX energy and momentum terms", () => {
    const a = ref.sources(1e20, 1e4, 10, 1e19, 8), b = one.sources(1e20, 1e4, 10, 1e19, 8), c = off.sources(1e20, 1e4, 10, 1e19, 8);
    expect(b).toEqual(a);
    expect(c.iEnergy - a.iEnergy).toBeCloseTo(1.5 * (8 - 3) * E_CHARGE * a.rCx, 0);
    expect(c.momentum).toBeCloseTo(-1e4 * a.sRec, 6);
  });
  it("with CX losses off the leg still converges and closes its books, and keeps more target pressure", () => {
    const r0 = ref.solve(), r1 = off.solve();
    expect(r0.converged && r1.converged).toBe(true);
    const d0 = ref.diagnostics(), d1 = off.diagnostics();
    expect(balanceProblems(d1)).toEqual([]);
    expect(Math.abs(d1.balance.residual) / d1.balance.in).toBeLessThan(1e-6);
    const pt = (l: Leg1D) => { const P = l.profile(), N = l.n - 1; return (P.n[N] * (P.T[N] + P.Ti[N]) + (l.mi * P.n[N] * P.v[N] ** 2) / E_CHARGE) / (P.n[0] * (P.T[0] + P.Ti[0])); };
    expect(pt(off)).toBeGreaterThan(pt(ref));
    void d0;
  });
});
