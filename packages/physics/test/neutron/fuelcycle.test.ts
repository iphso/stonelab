// Fuel-cycle residence-time model (src/neutron/fuelcycle.ts): invariants on the default parameters. Its agreement
// with Meschini et al. 2023 table 6 is checked in the private repository.
import { describe, expect, it } from "vitest";
import { burnRateKgPerS, doublingTime, expm, FUEL_CYCLE_DEFAULTS, requiredTbr } from "../../src/neutron/fuelcycle";

describe("fuel cycle (residence-time model)", () => {
  it("expm matches a 2x2 closed form", () => {
    // [[0, 1], [-1, 0]] t -> rotation
    const t = 0.7, E = expm(new Float64Array([0, t, -t, 0]), 2);
    expect(E[0]).toBeCloseTo(Math.cos(t), 12); expect(E[1]).toBeCloseTo(Math.sin(t), 12);
    const S = expm(new Float64Array([-5e3, 0, 0, -1e-3]), 2); // stiff diagonal
    expect(S[0]).toBeLessThan(1e-300 + 1e-12); expect(S[3]).toBeCloseTo(Math.exp(-1e-3), 10);
  });

  it("defaults burn at the example's 500 MW", () => {
    expect(FUEL_CYCLE_DEFAULTS.burnKgPerS / burnRateKgPerS(500)).toBeCloseTo(1, 2);
  });

  for (const ov of [{ doublingYr: 1 }, { doublingYr: 2, af: 0.9, fDir: 0.7, processingH: 1, tbe: 0.1 }]) {
    it(`storage touches the reserve and ends at twice the start-up inventory ${JSON.stringify(ov)}`, () => {
      const r = requiredTbr(ov);
      expect(r.tbrRequired).toBeGreaterThan(1);
      const min = Math.min(...r.storageKg);
      expect(min / r.reserveKg).toBeCloseTo(1, 4);
      expect(r.storageKg[r.storageKg.length - 1]! / (2 * r.startupKg)).toBeCloseTo(1, 4);
    });
  }

  it("doubling time inverts the required TBR", () => {
    const r = requiredTbr({ doublingYr: 3 });
    const d = doublingTime(r.tbrRequired);
    expect(d.years).toBeGreaterThan(2.9); expect(d.years).toBeLessThan(3.1);
    expect(doublingTime(0.99).years).toBe(Infinity);
  });

  it("is fast enough for a slider", () => {
    const t0 = performance.now(); requiredTbr({ tbe: 0.01 }); const ms = performance.now() - t0;
    expect(ms).toBeLessThan(500);
  });
});
