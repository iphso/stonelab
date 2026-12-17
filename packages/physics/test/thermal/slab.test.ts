import { describe, expect, it } from "vitest";
import { caseExponential, caseFiniteVolume, caseInteriorPeak, caseLinearK, caseTwoFilms, caseUniformMulti, caseUniformSingle } from "./cases.js";
import { cumulativeGeneration, generationMoment, solveSlab, type SlabLayer } from "../../src/thermal/slab.js";
import { constantConductivity, INCONEL718, invertKirchhoff, kirchhoff, TUNGSTEN, BERYLLIUM, conductivity } from "../../src/thermal/materials.js";

describe("thermal slab: closed forms to machine precision", () => {
  it("single layer, uniform generation, flux + film", () => expect(caseUniformSingle()).toBeLessThan(1e-14));
  it("three layers + contact resistance, T + film (secant)", () => expect(caseUniformMulti()).toBeLessThan(1e-13));
  it("exponential generation", () => expect(caseExponential()).toBeLessThan(1e-14));
  it("linear k(T) (exact Kirchhoff)", () => expect(caseLinearK()).toBeLessThan(1e-14));
  it("two convective faces", () => expect(caseTwoFilms()).toBeLessThan(1e-14));
  it("interior peak at the zero-flux point", () => {
    const d = caseInteriorPeak();
    expect(d).toBeGreaterThanOrEqual(-1e-9);
    expect(d).toBeLessThan(1e-6);
  });
});

describe("thermal slab: independent finite-volume solve (W cubic k + Inconel linear k)", () => {
  it("converges to the Kirchhoff solution at second order", () => {
    const r = caseFiniteVolume([50, 100, 200, 400]);
    for (let i = 1; i < r.length; i++) expect(r[i - 1].maxAbsK / r[i].maxAbsK).toBeGreaterThan(3.5);
    expect(r[r.length - 1].maxAbsK).toBeLessThan(2e-3);
  });
});

describe("thermal slab: bookkeeping", () => {
  it("generation integrals are consistent (uniform limit and total)", () => {
    const l: SlabLayer = { thickness: 0.02, material: constantConductivity(10), generation: 1234, decayLength: 0.007 };
    expect(cumulativeGeneration(l, l.thickness)).toBeCloseTo(1234, 9);
    const u: SlabLayer = { ...l, decayLength: Infinity };
    expect(generationMoment(u, 0.01)).toBeCloseTo((1234 / 0.02) * 0.01 * 0.01 / 2, 12);
    const big: SlabLayer = { ...l, decayLength: 1e9 };
    expect(Math.abs(generationMoment(big, 0.013) - generationMoment(u, 0.013)) / generationMoment(u, 0.013)).toBeLessThan(1e-8);
  });
  it("flux rises by exactly each layer's generation", () => {
    const layers: SlabLayer[] = [
      { thickness: 0.01, material: TUNGSTEN, generation: 3e5, decayLength: 0.1, contactToNext: 1e4 },
      { thickness: 0.01, material: INCONEL718, generation: 1e5, decayLength: 0.1 },
    ];
    const s = solveSlab(layers, { kind: "flux", q: 2e5 }, { kind: "convective", h: 5000, T: 820 });
    expect(s.qEnd[0] - s.qStart[0]).toBeCloseTo(3e5, 6);
    expect(s.qEnd[1]).toBeCloseTo(6e5, 6);
    expect(s.tEnd[0] - s.tStart[1]).toBeCloseTo(s.qEnd[0] / 1e4, 9); // contact jump
  });
  it("Kirchhoff inversion round-trips for every material", () => {
    for (const m of [TUNGSTEN, INCONEL718, BERYLLIUM]) for (const T of [500, 900, 1300]) {
      expect(invertKirchhoff(m, kirchhoff(m, T), T + 137)).toBeCloseTo(T, 9);
    }
  });
  it("property fits reproduce their anchor values", () => {
    expect(conductivity(TUNGSTEN, 300)).toBeCloseTo(172, 0);
    expect(conductivity(INCONEL718, 294.15)).toBeCloseTo(11.5, 0);
    expect(conductivity(BERYLLIUM, 800)).toBeCloseTo(107, -1);
  });
});
