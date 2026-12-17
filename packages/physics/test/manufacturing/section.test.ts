import { describe, expect, it } from "vitest";
import { beadHeight, printSection } from "../../src/manufacturing/fdm/section.js";

describe("as-printed section", () => {
  it("reads Serdeczny 2018 at its points and interpolates between them", () => {
    expect(beadHeight(1.0, 1.0)).toBeCloseTo(0.75, 6);
    expect(beadHeight(0.4, 0.5)).toBeCloseTo(0.68, 6);
    expect(beadHeight(1.0, 1.0, "cfd")).toBeCloseTo(0.89, 6);
    expect(beadHeight(0.7, 1.0)).toBeCloseTo((0.5 + 0.68) / 2, 6);
    expect(beadHeight(3, 1.0)).toBeCloseTo(0.8, 6); // clamped: a free strand far below the nozzle
  });

  it("commanded beads of a nozzle's area at one diameter's pitch are touching circles: 1 - pi/4 voids", () => {
    const r = printSection({ A: Math.PI / 4, t: 1, s: 1, layers: 8, roads: 10, layout: "aligned", model: "commanded" });
    expect(r.porosity).toBeCloseTo(1 - Math.PI / 4, 2);
    expect(r.lost).toBeLessThan(0.002); // cells of a circle
    expect(r.pitch).toBeCloseTo(1, 2);
  });

  it("the gap model conserves the plastic: voids and layer pitch obey A = s p (1 - voids)", () => {
    for (const layout of ["aligned", "skewed"] as const) {
      const r = printSection({ A: Math.PI / 4, t: 1, s: 1.15, layers: 10, roads: 14, layout });
      expect(r.lost).toBe(0);
      expect(Math.PI / 4 / (1.15 * r.pitch * (1 - r.porosity))).toBeCloseTo(1, 1);
    }
  });

  it("an over-filled layer (area > s t) rises above the commanded height instead of disappearing", () => {
    const A = 0.9, r = printSection({ A, t: 0.8, s: 1, layers: 8, roads: 12, layout: "aligned" }); // 12 % over
    expect(r.lost).toBeLessThan(0.02); // a road boxed in by the nozzle face and plastic: reported, not hidden
    expect(r.pitch).toBeGreaterThan(0.8); // part of the surplus leaves sideways (the coupons grew wider too)
    expect(r.porosity).toBeLessThan(0.05);
  });
});
