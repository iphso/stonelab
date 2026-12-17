import { describe, expect, it } from "vitest";
import { coarseShare, kernelSpectrum, kernelTarget, wakeKernels } from "../../src/liquid/wakes.js";

describe("wake kernels", () => {
  const { high, band, low, root } = wakeKernels();
  const directions = [0, Math.PI / 8, Math.PI / 4, (3 * Math.PI) / 8];

  it("keep a level sea level", () => {
    for (const taps of [high, band, low, root]) expect(Math.abs(kernelSpectrum(taps, 0, 0))).toBeLessThan(1e-9);
  });

  it("split |k| between the levels as meant", () => {
    let worst = 0;
    for (const [kind, taps] of [
      ["band", band],
      ["low", low],
    ] as const)
      for (const theta of directions)
        // (low but for its cusp at k = 0, which no short kernel has: the coarsest level's longest waves.)
        for (let k = kind === "low" ? 0.6 : 0.02; k <= 0.95 * Math.PI; k += 0.02)
          worst = Math.max(worst, Math.abs(kernelSpectrum(taps, k * Math.cos(theta), k * Math.sin(theta)) - kernelTarget(kind, k)));
    // Absolute, in rad per cell (|k| itself runs to pi).
    expect(worst).toBeLessThan(0.08);
  });

  it("sum over the levels, through the interpolation, to |k| -- never a negative stiffness", () => {
    let worstRel = 0;
    let min = Infinity;
    for (const theta of directions)
      for (let k = 0.005; k <= Math.PI; k += 0.005) {
        const [kx, kz] = [k * Math.cos(theta), k * Math.sin(theta)];
        const total = kernelSpectrum(high, kx, kz) + coarseShare(band, low, kx, kz);
        min = Math.min(min, total);
        if (k < 0.9 * Math.PI) worstRel = Math.max(worstRel, Math.abs(total - k) / k);
      }
    expect(min).toBeGreaterThan(0);
    // (Within 8% -- 4% in a wave's speed -- at every scale: what 17 x 17 kernels can do.)
    expect(worstRel).toBeLessThan(0.08);
  });

  it("give the coarsest level |k| for the waves it carries", () => {
    let worstRel = 0;
    for (const theta of directions)
      for (let k = 0.5; k <= 0.9 * Math.PI; k += 0.01) {
        const total = kernelSpectrum(high, k * Math.cos(theta), k * Math.sin(theta)) + kernelSpectrum(root, k * Math.cos(theta), k * Math.sin(theta));
        worstRel = Math.max(worstRel, Math.abs(total - k) / k);
      }
    expect(worstRel).toBeLessThan(0.05);
  });
});
