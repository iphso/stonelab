import { describe, expect, it } from "vitest";
import { dittusBoelter, gnielinski, petukhovFriction, ductConvection } from "../../src/thermal/convection.js";
import { allocChannel, marchChannel } from "../../src/thermal/channel.js";
import { FLIBE_ORNL4658, FLIBE_ROMATOSKI, FLIBE_SORBOM } from "../../src/thermal/materials.js";

describe("convection correlations (hand-calculated values)", () => {
  it("Dittus-Boelter at Re=1e4, Pr=10", () => expect(dittusBoelter(1e4, 10)).toBeCloseTo(91.565, 2));
  it("Petukhov friction at Re=1e4", () => expect(petukhovFriction(1e4)).toBeCloseTo(0.03148, 4));
  it("Gnielinski at Re=1e4, Pr=10", () => expect(gnielinski(1e4, 10)).toBeCloseTo(90.78, 1));
  it("laminar plates below Re 2300", () => {
    const c = ductConvection("gnielinski", 2000, 0.01, 0.04, 0.012, 2386, 1.1);
    expect(c.laminar).toBe(true);
    expect(c.f * c.Re).toBeCloseTo(96, 9);
  });
});

describe("FLiBe property sets", () => {
  it("agree with Sorbom 2015 Table 5 at 950 K within the quoted uncertainty", () => {
    for (const f of [FLIBE_ROMATOSKI, FLIBE_ORNL4658]) {
      expect(f.mu(950) / FLIBE_SORBOM.mu(950)).toBeGreaterThan(0.93);
      expect(f.mu(950) / FLIBE_SORBOM.mu(950)).toBeLessThan(1.07);
      expect(Math.abs(f.rho(950) / 1940 - 1)).toBeLessThan(0.02);
      expect(Math.abs(f.cp / 2400 - 1)).toBeLessThan(0.03);
    }
  });
});

describe("channel energy balance", () => {
  it("closes exactly for a fixed heat load", () => {
    const r = marchChannel({
      fluid: FLIBE_ROMATOSKI, massFlow: 1500, inletK: 800, hydraulicDiameter: 0.04, correlation: "dittus-boelter",
      nSegments: 37, segmentLength: () => 0.1, flowArea: () => 0.4, wallHeat: () => 1.3e6,
    }, allocChannel(37));
    expect(r.outletK).toBeCloseTo(800 + (37 * 1.3e6) / (1500 * 2386), 10);
    expect(r.tOut[10] - r.tIn[10]).toBeCloseTo(1.3e6 / (1500 * 2386), 12);
  });
});
