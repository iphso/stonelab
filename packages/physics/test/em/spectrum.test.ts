import { describe, expect, it } from "vitest";
import { decimate, frequencyGrid, peaks, spectrum } from "../../src/em/spectrum.js";

describe("spectrum and peaks", () => {
  it("finds two decaying tones to a small fraction of the bin spacing", () => {
    const dt = 1e-11;
    const n = 20_000;
    const samples = Float64Array.from({ length: n }, (_, i) => {
      const t = i * dt;
      return Math.exp(-t / 5e-8) * (Math.sin(2 * Math.PI * 1.61e9 * t) + 0.4 * Math.sin(2 * Math.PI * 2.07e9 * t + 1));
    });
    const freqs = frequencyGrid(1e9, 3e9, 401); // 5 MHz bins
    const [a, b] = peaks(freqs, spectrum(samples, dt, freqs), { count: 2 });
    expect(Math.abs(a!.frequency - 1.61e9)).toBeLessThan(1e6);
    expect(Math.abs(b!.frequency - 2.07e9)).toBeLessThan(1e6);
    expect(a!.magnitude).toBeGreaterThan(b!.magnitude);
  });

  it("decimates by averaging, which keeps a tone well below the new Nyquist rate", () => {
    const dt = 1e-11;
    const samples = Float64Array.from({ length: 64_000 }, (_, i) => Math.sin(2 * Math.PI * 1.9e9 * i * dt));
    const coarse = decimate(samples, 16);
    expect(coarse.length).toBe(4000);
    const freqs = frequencyGrid(1e9, 3e9, 201);
    const [p] = peaks(freqs, spectrum(coarse, 16 * dt, freqs), { count: 1 });
    expect(Math.abs(p!.frequency - 1.9e9)).toBeLessThan(2e6);
  });
});
