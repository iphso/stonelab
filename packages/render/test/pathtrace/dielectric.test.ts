import { describe, expect, it } from "vitest";
import { dielectricEvent, fresnel, refract } from "../../src/pathtrace/dielectric.js";

const IOR = 1.333;
type V3 = [number, number, number];
const dir = (deg: number, down = true): V3 => {
  const a = (deg * Math.PI) / 180;
  return [Math.sin(a), down ? -Math.cos(a) : Math.cos(a), 0];
};
const UP: V3 = [0, 1, 0];

describe("water's dielectric interface", () => {
  it("reflects 2% at normal incidence, and the same either way through", () => {
    const r0 = ((IOR - 1) / (IOR + 1)) ** 2;
    expect(fresnel(1, 1 / IOR)).toBeCloseTo(r0, 6);
    expect(fresnel(1, IOR)).toBeCloseTo(r0, 6);
    expect(r0).toBeCloseTo(0.0204, 3);
  });

  it("reflects everything past the critical angle from inside (asin(1/1.333) = 48.6 degrees), all at grazing", () => {
    const critical = (Math.asin(1 / IOR) * 180) / Math.PI;
    expect(fresnel(Math.cos(((critical - 0.5) * Math.PI) / 180), IOR)).toBeLessThan(1);
    expect(fresnel(Math.cos(((critical + 0.5) * Math.PI) / 180), IOR)).toBe(1);
    expect(fresnel(1e-6, 1 / IOR)).toBeGreaterThan(0.999);
    // from inside, past the critical angle the path always reflects, at full weight
    const e = dielectricEvent(dir(60, false), UP, true, IOR, 0, 0.999);
    expect(e.crossed).toBe(false);
    expect(e.weight).toBe(1);
    expect(e.dir[1]).toBeLessThan(0);
  });

  it("refracts by Snell's law, bending towards the normal going in", () => {
    for (const deg of [10, 30, 60, 80]) {
      const d = dir(deg);
      const t = refract(d, UP, 1 / IOR);
      expect(Math.hypot(...t)).toBeCloseTo(1, 6);
      // n1 sin(i) = n2 sin(t)
      expect(Math.sin((deg * Math.PI) / 180)).toBeCloseTo(IOR * Math.abs(t[0]), 6);
      expect(t[1]).toBeLessThan(0);
    }
  });

  it("is unbiased whatever the odds of reflecting: the weights' expectation is the Fresnel split", () => {
    for (const q of [0, 0.3, 0.7]) {
      for (const deg of [0, 45, 75, 88]) {
        const F = fresnel(Math.cos((deg * Math.PI) / 180), 1 / IOR);
        let refl = 0, refr = 0;
        const N = 4000;
        for (let i = 0; i < N; i++) {
          const e = dielectricEvent(dir(deg), UP, false, IOR, q, (i + 0.5) / N);
          if (e.crossed) refr += e.weight / N;
          else refl += e.weight / N;
        }
        expect(refl).toBeCloseTo(F, 3);
        expect(refr).toBeCloseTo(1 - F, 3);
      }
    }
  });

  it("works with the normal on either side (out of the liquid, met from inside)", () => {
    // a path inside going up meets the surface; the normal given points out of the liquid (up)
    const e = dielectricEvent(dir(20, false), UP, true, IOR, 0, 0.999);
    expect(e.crossed).toBe(true);
    expect(e.dir[1]).toBeGreaterThan(0);
    // leaving the water, it bends away from the normal
    expect(Math.abs(e.dir[0])).toBeCloseTo(IOR * Math.sin((20 * Math.PI) / 180), 6);
  });
});
