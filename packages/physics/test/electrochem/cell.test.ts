import { describe, expect, it } from "vitest";
import {
  REACTIONS, boudouardCOFraction, cellAt, cellAtVoltage, mixture, reversibleVoltage, SALTS, evalCorrelation,
  standardVoltage, twoRodG, gramsPerAmpHour, type Cell0D,
} from "../../src/electrochem";

describe("thermochem", () => {
  it("reproduces the literature set's decomposition-voltage fits", () => {
    // literature.json th_Edec_*: linear fits 700-1300 K, max deviation <= 0.004 V
    const fits: [string, ReturnType<typeof REACTIONS.chloride>, number, number][] = [
      ["NdCl3", REACTIONS.chloride("Nd"), 3.5277, -0.0007606],
      ["DyCl3", REACTIONS.chloride("Dy"), 3.3749, -0.0007192],
      ["Nd2O3/CO", REACTIONS.oxideCO("Nd"), 2.5107, -0.0009142],
      ["NdF3/CF4", REACTIONS.fluorideCF4("Nd"), 3.4324, -0.0003897],
      ["LiCl", REACTIONS.alkaliChloride("Li"), 4.0586, -0.0006314],
    ];
    for (const [, r, a, b] of fits) for (const T of [800, 1000, 1200]) expect(Math.abs(standardVoltage(r, T) - (a + b * T))).toBeLessThan(0.025);
  });

  it("Nd2O3 + C -> Nd + CO at 1323 K matches FactSage (Vogel & Friedrich, 1.297 V)", () => {
    expect(Math.abs(standardVoltage(REACTIONS.oxideCO("Nd"), 1323) - 1.297)).toBeLessThan(0.02);
  });

  it("Nernst: activities and Cl2 pressure move E_rev by RT/nF ln Q", () => {
    const r = REACTIONS.chloride("Nd"), T = 1000;
    const shift = reversibleVoltage(r, T, { NdCl3: 0.01, Cl2: 0.1 }) - standardVoltage(r, T);
    const RT_F = 8.314462618 * T / 96485.33212;
    expect(shift).toBeCloseTo((RT_F / 3) * (1.5 * Math.log(0.1) - Math.log(0.01)), 10);
  });

  it("Boudouard equilibrium: K = 1 (y_CO = 0.618 at 1 bar) between 940 and 990 K; carbon deposits as it cools", () => {
    expect(boudouardCOFraction(940)).toBeLessThan(0.618);
    expect(boudouardCOFraction(990)).toBeGreaterThan(0.618);
    expect(boudouardCOFraction(1300)).toBeGreaterThan(0.99);
    expect(boudouardCOFraction(700)).toBeLessThan(0.1);
  });
});

describe("salts", () => {
  it("Janz LiCl at 1000 K: ~630 S/m, ~1450 kg/m3; a mixture flags its extrapolated parts", () => {
    expect(evalCorrelation(SALTS.LiCl.kappa, 1000).value).toBeCloseTo(629.8, 0);
    expect(evalCorrelation(SALTS.LiCl.rho, 1000).value).toBeCloseTo(1451.4, 0);
    const m = mixture({ LiCl: 0.32, NdCl3: 0.5, LiF: 0.18 }, 1073);
    expect(m.x.NdCl3).toBeCloseTo(0.121, 2);
    expect(m.extrapolated).toContain("LiF");
    expect(m.kappa).toBeGreaterThan(100);
    expect(m.kappa).toBeLessThan(700);
  });
});

describe("cell0d", () => {
  const c: Cell0D = {
    T: 1073, Erev: 2.9,
    anode: { area: 4e-4, i0: 2000, alphaA: 0.5, alphaC: 0.5 },
    cathode: { area: 4e-4, i0: 2000, alphaA: 0.5, alphaC: 0.5 },
    Rbath: 0.2, Rext: 0.05, jLoss: 500,
  };
  it("V(I) and I(V) are inverse; overpotentials are symmetric for symmetric electrodes", () => {
    const s = cellAt(c, 2);
    expect(s.etaA).toBeCloseTo(s.etaC, 8);
    const back = cellAtVoltage(c, s.V);
    expect(back.I).toBeCloseTo(2, 6);
    expect(cellAtVoltage(c, 2.8).I).toBe(0);
  });
  it("CE = 1 - I_loss / I: rises with current", () => {
    expect(cellAt(c, 0.4).ce).toBeCloseTo(0.5, 10);
    expect(cellAt(c, 2).ce).toBeCloseTo(0.9, 10);
  });
  it("two-rod geometric resistance: arccosh form, symmetric in the radii", () => {
    expect(twoRodG(0.003, 0.003, 0.03)).toBeCloseTo(Math.acosh(5) / Math.PI, 12);
    expect(twoRodG(0.002, 0.004, 0.03)).toBeCloseTo(twoRodG(0.004, 0.002, 0.03), 12);
  });
  it("Faraday is consistent with specific energy bookkeeping", () => {
    expect(gramsPerAmpHour("Nd", 3)).toBeGreaterThan(1.79);
  });
});

describe("heat balance", () => {
  it("Gibbs-Helmholtz enthalpy is exact for a quadratic G(T)", async () => {
    const { enthalpyFromGibbsTable } = await import("../../src/electrochem/heat");
    const a = -1e6, b = 250, c = -0.01;
    const T = [298.15, 600, 700, 800, 900, 1000];
    const t = { T, G: T.map(x => a + b * x + c * x * x) };
    for (const x of [650, 820, 990]) expect(enthalpyFromGibbsTable(t, x)).toBeCloseTo(a - c * x * x, 6);
  });

  it("recovers JANAF formation enthalpies of CO and CO2 at 1000 K", async () => {
    const { formationEnthalpy } = await import("../../src/electrochem/heat");
    // JANAF dfH(1000 K): CO -111.983, CO2 -394.623 kJ/mol (recalled from the tables, not re-read)
    expect(Math.abs(formationEnthalpy("CO", 1000) / 1000 + 111.983)).toBeLessThan(0.3);
    expect(Math.abs(formationEnthalpy("CO2", 1000) / 1000 + 394.623)).toBeLessThan(0.3);
  });

  it("thermoneutral voltage matches the intercept of the literature E_dec(T) fits", async () => {
    // E = a + bT with constant dH, dS has dH/(nF) = a exactly; the real dCp moves it by < 0.03 V
    const { thermoneutralVoltage } = await import("../../src/electrochem/heat");
    expect(Math.abs(thermoneutralVoltage(REACTIONS.chloride("Nd"), 1000) - 3.5277)).toBeLessThan(0.03);
    expect(Math.abs(thermoneutralVoltage(REACTIONS.chloride("Dy"), 900) - 3.3749)).toBeLessThan(0.03);
    expect(Math.abs(thermoneutralVoltage(REACTIONS.oxideCO("Nd"), 1200) - 2.5107)).toBeLessThan(0.03);
  });

  it("wall loss matches a one-layer analytic wall with a fixed film", async () => {
    const { wallHeatFlux } = await import("../../src/electrochem/heat");
    const { constantConductivity } = await import("../../src/thermal/materials");
    const layer = { thickness: 0.1, material: constantConductivity(0.5), generation: 0, decayLength: Infinity };
    const r = wallHeatFlux([layer], 1000, 300, 20, 0);   // no radiation: q = dT / (L/k + 1/h)
    expect(r.q).toBeCloseTo(700 / (0.2 + 0.05), 6);
    const rr = wallHeatFlux([layer], 1000, 300, 20, 0.8);  // radiation adds loss, cools nothing below ambient
    expect(rr.q).toBeGreaterThan(r.q);
    expect(rr.Tshell).toBeGreaterThan(300);
  });
});

describe("divalent shuttle", () => {
  it("comproportionation conserves metal and has the right limits", async () => {
    const { comproportionation } = await import("../../src/electrochem/shuttle");
    const T = 1000, x = 0.1;
    const lo = comproportionation(x, -1, T), hi = comproportionation(x, 1, T), mid = comproportionation(x, 0, T);
    expect(lo.x2 / x).toBeLessThan(1e-3);               // III very stable: no M2+
    expect(hi.x2 / x).toBeGreaterThan(0.999);           // II very stable: all M2+
    expect(mid.x2 ** 3).toBeCloseTo(mid.x3 ** 2, 10);   // K = 1
    expect(mid.x2 + mid.x3).toBeCloseTo(x, 12);
    // fluoride complexation lowers M2+
    expect(comproportionation(x, 0, T, 0.3).x2).toBeLessThan(mid.x2);
  });
});

describe("stripping coulometry", () => {
  it("recaptured M2+ fraction is D-free and matches a finite-difference solve (0.636, 0.750, 0.797 at s = 1, 2.5, 4)", async () => {
    const { strippingRecapture, recapturedFraction, strippingCE } = await import("../../src/electrochem/shuttle");
    const rec = strippingRecapture(4, 2e-3);
    for (const [s, R] of [[1, 0.6366], [2.5, 0.75], [4, 0.7974]]) expect(recapturedFraction(s, 0, rec)).toBeCloseTo(R, 2);
    for (let j = 1; j < rec.h.length; j++) expect(rec.h[j]).toBeLessThanOrEqual(rec.h[j - 1] + 1e-12);
    expect(recapturedFraction(4, 0.5, rec)).toBeLessThan(recapturedFraction(4, 0.05, rec));
    expect(strippingCE(0, 0.8)).toBeCloseTo(0.8);
    expect(strippingCE(1, 0.8)).toBe(1);
  });
});

describe("free-convection mass transfer", () => {
  const base = { L: 0.03, n: 3, D: 6e-9, cBulk: 5000, rho: 2600, dRhoDc: 0.15, eta: 1.5e-3 };
  it("limiting current is the Wilke-Eisenberg-Tobias correlation at full depletion", async () => {
    const { freeConvectionLayer, FARADAY } = await import("../../src/electrochem");
    const r = freeConvectionLayer({ ...base, j: 1e9 });
    const nu = base.eta / base.rho, Ra = 9.81 * (base.dRhoDc * base.cBulk / base.rho) * base.L ** 3 / nu ** 2 * (nu / base.D);
    expect(r.limited).toBe(true);
    expect(r.jLim).toBeCloseTo(0.66 * Math.pow(Ra, 0.25) * base.n * FARADAY * base.D * base.cBulk / base.L, 6);
  });
  it("below the limit the layer is self-consistent and scales as L^(1/5) j^(-1/5)", async () => {
    const { freeConvectionLayer, FARADAY } = await import("../../src/electrochem");
    const a = freeConvectionLayer({ ...base, j: 2000 });
    expect(a.limited).toBe(false);
    expect(a.dc).toBeCloseTo(2000 * a.delta / (base.n * FARADAY * base.D), 8);
    const s = freeConvectionLayer({ ...base, j: 2000, L: 0.002 }), b = freeConvectionLayer({ ...base, j: 2000, L: 0.002 * 32 }), c = freeConvectionLayer({ ...base, j: 2000 * 32, L: 0.002 });
    expect([s.regime, b.regime, c.regime]).toEqual(["laminar", "laminar", "laminar"]);
    expect(b.delta / s.delta).toBeCloseTo(2, 4);         // 32^(1/5)
    expect(s.delta / c.delta).toBeCloseTo(2, 4);
  });
});

describe("axisymmetric bath conductance", () => {
  it("coaxial cylinders: G = 2 pi kappa L / ln(b/a)", async () => {
    const { solveAxisym } = await import("../../src/electrochem");
    const a = 0.01, b = 0.04, L = 0.05, kappa = 100;
    const r = solveAxisym({ R: 0.045, H: L, h: 0.0005, kappa, cell: (x) => (x < a ? "anode" : x > b ? "cathode" : "salt") });
    expect(r.G / (2 * Math.PI * kappa * L / Math.log(b / a))).toBeCloseTo(1, 2);
  });
  it("parallel plates: G = kappa pi R^2 / d, and a void factor scales it", async () => {
    const { solveAxisym } = await import("../../src/electrochem");
    const R = 0.03, d = 0.02, kappa = 100, h = 0.0005;
    const cell = (_r: number, z: number) => (z < h ? ("cathode" as const) : z > d + h ? ("anode" as const) : ("salt" as const));
    const r = solveAxisym({ R, H: d + 2 * h, h, kappa, cell });
    expect(r.G / (kappa * Math.PI * R * R / d)).toBeCloseTo(1, 3);
    const v = solveAxisym({ R, H: d + 2 * h, h, kappa, cell, kappaFactor: () => 0.5 });
    expect(v.G / r.G).toBeCloseTo(0.5, 6);
  });
});
