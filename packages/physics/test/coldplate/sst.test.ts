/**
 * The shared SST closure (turbulence/sst.ts): analytic limits of Menter's model.
 *   log layer: k = u_tau^2 / sqrt(betaStar), omega = u_tau / (sqrt(betaStar) kappa y) gives
 *     nu_t = kappa u_tau y, P_k = epsilon (= betaStar k omega), and F1 = 1 near the wall;
 *   viscous sublayer: omegaWall -> 6 nu / (beta1 y^2) as k -> 0;
 *   production limiter and the inlet relations.
 * The developed-channel comparison with the Python model is validation/coldplate/sst_channel.
 */
import { describe, expect, it } from "vitest";
import { KAPPA, SPALDING_E, SST, kaderTPlus, nearWallEddyViscosity, nearWallHeat, omegaWall, spaldingUPlus, spaldingUPlusAt, spaldingViscosity, spaldingYPlus, sstBlend, sstInlet, sstPk, sstTerms, thermalWallConductivity } from "../../src/turbulence/sst";

describe("SST closure", () => {
  const nu = 1e-6, ut = 0.05;
  it("log-layer equilibrium: nu_t = kappa u_tau y and P_k = epsilon", () => {
    for (const yp of [30, 100, 300]) {
      const y = (yp * nu) / ut;
      const k = ut ** 2 / Math.sqrt(SST.betaStar), w = ut / (Math.sqrt(SST.betaStar) * KAPPA * y);
      const S = ut / (KAPPA * y), S2 = S * S; // du/dy of the log law; S2 = 2 S:S = (du/dy)^2
      const b = sstBlend(k, w, y, nu, 0);
      expect(b.F1).toBeGreaterThan(0.99);
      const t = sstTerms(k, w, S2, b);
      expect(t.nut / (KAPPA * ut * y)).toBeCloseTo(1, 10);
      expect(sstPk(t.G, k, w) / (SST.betaStar * k * w)).toBeCloseTo(1, 10);
      // Inner-layer coefficients when F1 = 1.
      expect(t.beta).toBeCloseTo(SST.beta1, 3);
      expect(t.gamma).toBeCloseTo(SST.gamma1, 3);
    }
  });
  it("sublayer omega and the production limiter", () => {
    const y = 1e-6;
    expect(omegaWall(0, nu, y) / ((6 * nu) / (SST.beta1 * y * y))).toBeCloseTo(1, 12);
    expect(omegaWall(1e-12, nu, y)).toBeGreaterThan(omegaWall(0, nu, y));
    expect(sstPk(1e9, 1, 1)).toBeCloseTo(SST.c1 * SST.betaStar, 12);
  });
  it("Kato-Launder: S Omega production equals S^2 in shear, vanishes in irrotational strain", () => {
    const k = 1e-3, w = 50, y = 1e-3, b = sstBlend(k, w, y, nu, 0), S2 = 400;
    const plain = sstTerms(k, w, S2, b);
    const shear = sstTerms(k, w, S2, b, Math.sqrt(S2 * S2)); // simple shear: Omega^2 = S2
    expect(shear.G).toBeCloseTo(plain.G, 12);
    expect(shear.GbyNu).toBeCloseTo(plain.GbyNu, 12);
    expect(shear.nut).toBe(plain.nut);
    const stag = sstTerms(k, w, S2, b, 0); // stagnation point: Omega = 0
    expect(stag.G).toBe(0);
    expect(stag.GbyNu).toBe(0);
    expect(stag.nut).toBe(plain.nut); // the nu_t limiter keeps S
  });
  it("inlet: k = 1.5 (I U)^2, omega = sqrt(k) / (Cmu^1/4 l)", () => {
    const { k, omega } = sstInlet(2, 0.05, 0.01);
    expect(k).toBeCloseTo(1.5 * 0.01, 12);
    expect(omega).toBeCloseTo(Math.sqrt(k) / (SST.betaStar ** 0.25 * 0.01), 10);
  });
  it("Spalding wall function: exact inverse of the law; laminar in the sublayer, log law above", () => {
    const yOf = (u: number) => { const x = KAPPA * u; return u + (Math.exp(x) - 1 - x - x * x / 2 - x * x * x / 6) / SPALDING_E; };
    for (const up of [0.01, 0.5, 3, 8, 12, 16, 22, 26]) {
      const yp = yOf(up);
      expect(spaldingUPlus(up * yp) / up).toBeCloseTo(1, 10);
    }
    // mu_w = mu Re_P / u+^2 -> mu in the sublayer; -> mu y+ kappa / ln(E y+) in the log layer.
    const nu = 1e-6, yw = 1e-4;
    expect(spaldingViscosity(1e-3, (0.5 * nu) / yw, nu, yw) / 1e-3).toBeCloseTo(1, 4);
    const up = 24, yp = yOf(up), U = (up * yp * nu) / yw;
    expect(spaldingViscosity(1e-3, U, nu, yw) / ((1e-3 * yp * KAPPA) / Math.log(SPALDING_E * yp))).toBeCloseTo(1, 2);
  });
  it("F2 strain limiter caps nu_t at a1 k / (F2 S) in a strong shear layer", () => {
    const k = 1, w = 1, S2 = 100, b = { F1: 1, F2: 1 };
    expect(sstTerms(k, w, S2, b).nut).toBeCloseTo((SST.a1 * k) / Math.sqrt(S2), 12);
  });
  it("Kader T+: conductive sublayer Pr y+, log layer 2.12 ln y+ + beta(Pr)", () => {
    for (const Pr of [0.71, 6, 50]) {
      expect(kaderTPlus(0.05, Pr) / (Pr * 0.05)).toBeCloseTo(1, 3);
      const beta = (3.85 * Pr ** (1 / 3) - 1.3) ** 2 + 2.12 * Math.log(Pr);
      expect(kaderTPlus(1000, Pr) / (2.12 * Math.log(1001) + beta)).toBeCloseTo(1, 5);
    }
  });
  it("thermal wall function: laminar k at small y+, Kader's drop in the log layer", () => {
    const kL = 0.6, rcp = 4.18e6, nuW = 1e-6, Pr = (rcp * nuW) / kL;
    expect(thermalWallConductivity(kL, rcp, 0.05, nuW, 1e-6) / kL).toBeCloseTo(1, 2); // y+ 0.05
    const yw = 1e-3, ut = 0.05, yp = (ut * yw) / nuW; // y+ 50
    const kw = thermalWallConductivity(kL, rcp, ut, nuW, yw);
    expect((rcp * ut * yw) / kw / kaderTPlus(yp, Pr)).toBeCloseTo(1, 10); // q yw / k_w = drop
  });
  it("near-wall layers: Spalding inverse, the law's own slopes, laminar sublayer", () => {
    for (const up of [0.5, 5, 12, 20]) expect(spaldingUPlusAt(spaldingYPlus(up)) / up).toBeCloseTo(1, 9);
    const nu = 1e-6, ut = 0.05;
    // A thin cell at y+ 40: nu_t / nu = dy+/du+ - 1 = (kappa/E)(e^(kappa u+) - 1 - kappa u+ - (kappa u+)^2/2),
    // which approaches kappa y+ only slowly (0.73 kappa y+ here; DNS channels give ~0.8).
    const y = (40 * nu) / ut, h = (0.5 * nu) / ut, u40 = spaldingUPlusAt(40), kx = KAPPA * u40;
    const m = nearWallEddyViscosity(nu, ut, y, h);
    expect(m.nut / nu / ((KAPPA / SPALDING_E) * (Math.exp(kx) - 1 - kx - (kx * kx) / 2))).toBeCloseTo(1, 4);
    expect(m.nut / (KAPPA * 40 * nu)).toBeGreaterThan(0.7);
    expect(m.nut / (KAPPA * 40 * nu)).toBeLessThan(0.85);
    expect(m.weight).toBeCloseTo(2 / 3, 9);
    // Sublayer: no eddy viscosity.
    expect(nearWallEddyViscosity(nu, ut, (1 * nu) / ut, h).nut / nu).toBeLessThan(1e-3);
    // Heat: the same cell conducts with the slope of Kader's law, k / k_lam = Pr / (dT+/dy+), which
    // tends to Pr (1 + y+) / 2.12 (within 8% at y+ 40).
    const kL = 0.6, rcp = 4.18e6, Pr = (rcp * nu) / kL, t = nearWallHeat(kL, rcp, ut, nu, y, h);
    const slope = (kaderTPlus(40.25, Pr) - kaderTPlus(39.75, Pr)) / 0.5;
    expect(t.k / kL / (Pr / slope)).toBeCloseTo(1, 4);
    expect(t.k / kL / ((Pr * 41) / 2.12)).toBeGreaterThan(0.9);
  });
});
