/** The ST-FLIP-specific math, as plain TypeScript -- the single place these formulas are
 * written down outside WGSL, so they can be unit-tested against the paper's own claims
 * (normalization, unbiasedness, bounded time residuals) without a GPU. The WGSL in
 * shaders.ts mirrors these functions one-for-one; keep them in sync.
 *
 * Reference: B. Braun, R. Winchenbach, J. Bender, N. Thuerey, "Spatiotemporal FLIP for Fast
 * Free-Surface and Two-Phase Simulation With Very Large Time Steps", ACM TOG 45(4), 2026
 * (SIGGRAPH 2026). Equation numbers below are the paper's. */

/** 1D poly6 profile `max(0, (1 - r^2)^3)` (Eq. 18's building block). */
export function poly6(r: number): number {
  const s = 1 - r * r;
  return s > 0 ? s * s * s : 0;
}

/** Normalization making the 1D poly6 profile integrate to 1 over [-1, 1]: 35/32. */
export const POLY6_NORM_1D = 35 / 32;

/** Separable spatial P2G kernel W_S (Eq. 18), in grid-normalized coordinates. Support is
 * |r_d| < 1 in each dimension -- the same two nodes per axis a trilinear kernel touches. */
export function spatialKernel(rx: number, ry: number, rz: number): number {
  return POLY6_NORM_1D ** 3 * poly6(rx) * poly6(ry) * poly6(rz);
}

/** One-sided temporal kernel W_T (Eq. 19): a poly6 shifted to peak at tau = +1/2 (the
 * forward edge of the current time slab) and truncated there, normalized to integrate
 * to 1 over tau in [-1/2, 1/2]. `tau` is the particle's sample time relative to t_n in
 * units of the previous step, i.e. tau = -deltaT_p / dtPrev. */
export function temporalKernel(tau: number): number {
  if (tau > 0.5) return 0;
  return (35 / 16) * poly6(tau - 0.5);
}

/** Per-particle time-jitter update (Eqs. 10-11). Returns the particle's actual advection
 * time for this step and its carried-over residual for the next.
 * `xi` is the uniform deviate in [-1/2, 1/2); `gamma` the (possibly locally attenuated)
 * jitter strength in [0, 1]. */
export function jitterStep(dt: number, residual: number, xi: number, gamma: number): { dtAct: number; residual: number } {
  const dtAct = Math.min(Math.max(dt + residual + gamma * xi * dt, 0), 2 * dt);
  return { dtAct, residual: dt + residual - dtAct };
}

/** Adaptive jitter attenuation (Algorithm 1, line 25): full jitter once a particle moves at
 * least one cell per step, fading to none in calm regions to cut Monte Carlo surface noise
 * on still water. */
export function jitterGamma(speed: number, dt: number, dx: number): number {
  const s = Math.min(Math.max((speed * dt) / dx, 0), 1);
  return s * s * (3 - 2 * s);
}

/** Reference mass m_0 (Sec. 3.6): the expected face mass estimate under a uniform
 * particle distribution with `particlesPerCell` unit-mass particles and sample times
 * uniform over the slab. Both kernels integrate to 1, so the expectation is exact:
 * E[m] = ppc * (integral of W_S) * E[W_T(tau)] = ppc. The paper estimates this numerically;
 * with normalized kernels it doesn't need to be (test/stflip.test.ts checks the two agree). */
export function referenceMass(particlesPerCell: number): number {
  return particlesPerCell;
}

/** Phase field from a face's accumulated mass (Eq. 13): C(m / (eta * m0)), C(x) = min(sqrt x, 1). */
export function phaseField(mass: number, etaM0: number): number {
  return Math.min(Math.sqrt(Math.max(mass, 0) / etaM0), 1);
}

/** Mean of W_T over a slab whose sample times were jittered with strength `gamma`
 * (Sec. 3.10): (945 + 105 g^2 - 21 g^4 - 5 g^6) / 1024, from 945/1024 (no jitter, every
 * sample at tau = 0) to 1 (full jitter). Dividing a particle's temporal weight by this makes
 * the mass estimator unbiased for any gamma -- the "re-scaling m0" the paper notes is exact
 * in theory; Tide needs it because its volume correction reads absolute density. */
export function temporalMeanWeight(gamma: number): number {
  const g2 = gamma * gamma;
  return (945 + 105 * g2 - 21 * g2 * g2 - 5 * g2 * g2 * g2) / 1024;
}
