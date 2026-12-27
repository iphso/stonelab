import { describe, expect, it } from "vitest";
import { waveNumber } from "../../src/liquid/sea.js";
import { dispersion, DETAIL_SIZE, oceanOf } from "../../src/liquid/ocean.js";

const g = 9.81;

describe("waveNumber", () => {
  it("solves the dispersion relation", () => {
    const omega = (2 * Math.PI) / 1.15;
    const k = waveNumber(omega, 0.35, g);
    expect(g * k * Math.tanh(k * 0.35)).toBeCloseTo(omega * omega, 9);
  });

  it("matches the deep- and shallow-water limits", () => {
    // Deep: w^2 = g k.
    expect(waveNumber(10, 100, g)).toBeCloseTo(100 / g, 6);
    // Shallow: w = k sqrt(g d).
    const d = 0.01;
    expect(waveNumber(0.1, d, g)).toBeCloseTo(0.1 / Math.sqrt(g * d), 3);
  });
});

describe("oceanOf", () => {
  const sea = { level: 0.35, floor: 0, waves: { height: 0.09, period: 1.15, zone: 0.8 } };
  const dx = 1 / 32;

  it("has no ocean without waves", () => {
    expect(oceanOf({ level: 0.3, floor: 0 }, g, dx)).toBeNull();
  });

  it("swell and detail together carry the spectrum's energy (Hs^2 / 16)", () => {
    const ocean = oceanOf(sea, g, dx)!;
    const swell = ocean.swell.reduce((s, w) => s + (w.amplitude * w.amplitude) / 2, 0);
    expect(swell).toBeCloseTo(ocean.variance.swell, 9);
    // The detail's variance: its spectrum over the finest lattice that holds its band.
    let detail = 0;
    const L = ocean.tiles[0]!;
    const dk = (2 * Math.PI) / L;
    const n = 4 * DETAIL_SIZE;
    for (let i = -n / 2; i < n / 2; i++) for (let j = -n / 2; j < n / 2; j++) detail += ocean.detailSpectrum(i * dk, j * dk) * dk * dk;
    // Most of the energy is in the swell; the rest within a few percent (the lattice's tail).
    expect(swell / ocean.variance.total).toBeGreaterThan(0.9);
    expect((swell + detail) / ocean.variance.total).toBeGreaterThan(0.97);
    expect((swell + detail) / ocean.variance.total).toBeLessThan(1.03);
  });

  it("swell waves obey the dispersion relation and travel onshore", () => {
    const ocean = oceanOf(sea, g, dx)!;
    for (const w of ocean.swell) {
      const k = Math.hypot(w.kx, w.kz);
      expect(g * k * Math.tanh(k * ocean.depth)).toBeCloseTo(w.omega * w.omega, 6);
      // Shorter than the cut is detail.
      expect(k).toBeLessThan(1.25 * ocean.kCut);
      expect(w.kx).toBeGreaterThan(0);
    }
    expect(dispersion(ocean.kCut, 100, g)).toBeGreaterThan(Math.sqrt(g * ocean.kCut));
  });

  it("is the same every time for a seed", () => {
    expect(JSON.stringify(oceanOf(sea, g, dx)!.swell)).toBe(JSON.stringify(oceanOf(sea, g, dx)!.swell));
  });
});

describe("a focused wave group (sea.waves.focus)", () => {
  const sea = (focus?: { at: [number, number]; t: number; strength: number }) => ({ level: 16, floor: 0, waves: { height: 8, period: 10.5, zone: 60, direction: 0, spread: 4, components: 32, seed: 7, ...(focus ? { focus } : {}) } });
  const eta = (o: NonNullable<ReturnType<typeof oceanOf>>, x: number, z: number, t: number) => o.swell.reduce((a, w) => a + w.amplitude * Math.cos(w.kx * x + w.kz * z - w.omega * t + w.phase), 0);
  it("puts every crest at the focus at strength 1, and draws the phases part way at less", () => {
    const at: [number, number] = [70, 28];
    const full = oceanOf(sea({ at, t: 64.5, strength: 1 }), g, 1 / 6)!;
    const sum = full.swell.reduce((a, w) => a + w.amplitude, 0);
    expect(eta(full, at[0], at[1], 64.5)).toBeCloseTo(sum, 6);
    const none = oceanOf(sea(), g, 1 / 6)!;
    const part = oceanOf(sea({ at, t: 64.5, strength: 0.28 }), g, 1 / 6)!;
    // the same waves, only their phases moved; the crest there grows
    expect(part.swell.map((w) => [w.kx, w.kz, w.amplitude])).toEqual(none.swell.map((w) => [w.kx, w.kz, w.amplitude]));
    expect(eta(part, at[0], at[1], 64.5)).toBeGreaterThan(eta(none, at[0], at[1], 64.5) + 1);
  });
});
