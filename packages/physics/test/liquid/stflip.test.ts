import { describe, expect, it } from "vitest";
import { jitterGamma, jitterStep, phaseField, poly6, referenceMass, spatialKernel, temporalKernel, temporalMeanWeight } from "../../src/liquid/stflip.js";

/** Deterministic PRNG so the Monte Carlo checks are reproducible. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function integrate(f: (x: number) => number, a: number, b: number, n = 20000): number {
  const h = (b - a) / n;
  let sum = 0.5 * (f(a) + f(b));
  for (let i = 1; i < n; i++) sum += f(a + i * h);
  return sum * h;
}

describe("ST-FLIP kernels", () => {
  it("normalizes the spatial kernel to unit integral (Eq. 18)", () => {
    const oneD = integrate((r) => (35 / 32) * poly6(r), -1, 1);
    expect(oneD).toBeCloseTo(1, 6);
    expect(spatialKernel(0, 0, 0)).toBeCloseTo((35 / 32) ** 3, 12);
    expect(spatialKernel(1, 0, 0)).toBe(0);
  });

  it("temporal kernel integrates to 1 over the slab and peaks at its forward edge (Eq. 19)", () => {
    expect(integrate(temporalKernel, -0.5, 0.5)).toBeCloseTo(1, 6);
    expect(temporalKernel(0.5)).toBeCloseTo(35 / 16, 12);
    expect(temporalKernel(-0.5)).toBe(0);
    expect(temporalKernel(0.6)).toBe(0);
    // One-sided: later samples in the slab always weigh more.
    expect(temporalKernel(0.25)).toBeGreaterThan(temporalKernel(0));
    expect(temporalKernel(0)).toBeGreaterThan(temporalKernel(-0.25));
  });

  it("matches the paper's closed form for the mean weight under attenuated jitter (Sec. 3.10)", () => {
    for (const gamma of [0, 0.3, 0.7, 1]) {
      const mean = integrate((t) => temporalKernel(gamma * t), -0.5, 0.5);
      const closedForm = (945 + 105 * gamma ** 2 - 21 * gamma ** 4 - 5 * gamma ** 6) / 1024;
      expect(mean).toBeCloseTo(closedForm, 5);
      expect(temporalMeanWeight(gamma)).toBeCloseTo(mean, 5);
    }
  });

  it("the analytic reference mass matches a Monte Carlo estimate of E[m] (Sec. 3.6)", () => {
    // Uniform particles (ppc per unit cell) in a 4x4x4 patch around a face at the origin,
    // sample times uniform over the slab -- the paper's own numerical procedure for m0.
    const ppc = 8;
    const rand = mulberry32(7);
    const trials = 400;
    let total = 0;
    for (let t = 0; t < trials; t++) {
      let m = 0;
      for (let p = 0; p < ppc * 64; p++) {
        const x = rand() * 4 - 2;
        const y = rand() * 4 - 2;
        const z = rand() * 4 - 2;
        const tau = rand() - 0.5;
        m += spatialKernel(Math.abs(x), Math.abs(y), Math.abs(z)) * temporalKernel(tau);
      }
      total += m;
    }
    expect(total / trials).toBeCloseTo(referenceMass(ppc), 0);
    expect(Math.abs(total / trials - referenceMass(ppc)) / referenceMass(ppc)).toBeLessThan(0.03);
  });

  it("phase field saturates at 1 in bulk liquid and is 0 in empty space (Eq. 13)", () => {
    const etaM0 = 0.5 * referenceMass(8);
    expect(phaseField(8, etaM0)).toBe(1);
    expect(phaseField(0, etaM0)).toBe(0);
    expect(phaseField(1, etaM0)).toBeCloseTo(Math.sqrt(0.25), 12);
  });
});

describe("ST-FLIP temporal jitter (Eqs. 10-11)", () => {
  it("keeps sample times uniformly spread over the slab at constant dt", () => {
    const rand = mulberry32(3);
    const dt = 0.01;
    const residuals: number[] = [];
    let r = 0;
    for (let step = 0; step < 20000; step++) {
      const { residual } = jitterStep(dt, r, rand() - 0.5, 1);
      r = residual;
      residuals.push(r / dt);
    }
    // Without clamping, residual_{n+1} = -xi*dt, i.e. Uniform(-1/2, 1/2) in slab units.
    const mean = residuals.reduce((a, b) => a + b, 0) / residuals.length;
    const variance = residuals.reduce((a, b) => a + (b - mean) ** 2, 0) / residuals.length;
    expect(mean).toBeCloseTo(0, 1);
    expect(variance).toBeCloseTo(1 / 12, 2);
  });

  it("never drifts: |residual| <= dtMax/2 under abrupt dt changes (Appendix A)", () => {
    const rand = mulberry32(11);
    const dtMax = 0.02;
    let r = 0;
    let maxResidual = 0;
    let minDtAct = Infinity;
    let maxOvershoot = -Infinity;
    let advanced = 0;
    let globalTime = 0;
    for (let step = 0; step < 50000; step++) {
      // Adversarial schedule: dt jumps between tiny and dtMax.
      const dt = rand() < 0.5 ? dtMax : dtMax * (0.01 + 0.2 * rand());
      const { dtAct, residual } = jitterStep(dt, r, rand() - 0.5, rand());
      minDtAct = Math.min(minDtAct, dtAct);
      maxOvershoot = Math.max(maxOvershoot, dtAct - 2 * dt);
      r = residual;
      advanced += dtAct;
      globalTime += dt;
      maxResidual = Math.max(maxResidual, Math.abs(r));
    }
    expect(minDtAct).toBeGreaterThanOrEqual(0);
    expect(maxOvershoot).toBeLessThanOrEqual(1e-15);
    expect(maxResidual).toBeLessThanOrEqual(dtMax / 2 + 1e-12);
    // The residual is exactly the particle/global time mismatch.
    expect(globalTime - advanced).toBeCloseTo(r, 9);
  });

  it("reduces to plain FLIP stepping when jitter is off", () => {
    expect(jitterStep(0.01, 0, 0.4, 0)).toEqual({ dtAct: 0.01, residual: 0 });
  });

  it("attenuates jitter smoothly with local CFL (Algorithm 1, line 25)", () => {
    expect(jitterGamma(0, 0.01, 0.1)).toBe(0);
    expect(jitterGamma(10, 0.01, 0.1)).toBe(1);
    expect(jitterGamma(5, 0.01, 0.1)).toBeCloseTo(0.5, 12);
  });
});
