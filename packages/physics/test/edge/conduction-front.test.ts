import { describe, expect, it } from "vitest";
import { conductionFront, type LegProfile } from "../../src/edge";

// Conducted power P ~ -A d(T^3.5)/ds. Build T so P is constant upstream, then falls linearly to zero
// over [s1, s2] (a uniform loss region); the loss peak is inside it and the 50% window is half its width.
describe("conductionFront (Cowley 2022 definition)", () => {
  it("finds a uniform loss region and its 50% window", () => {
    const N = 2001, L = 100, s1 = 60, s2 = 80, P0 = 1;
    const s = new Float64Array(N), area = new Float64Array(N).fill(1), T = new Float64Array(N);
    let t72 = 1e6; // T^3.5 at s = 0, decreasing by the integrated power
    for (let i = 0; i < N; i++) {
      s[i] = (L * i) / (N - 1);
      if (i > 0) { const m = 0.5 * (s[i] + s[i - 1]); const P = m < s1 ? P0 : m < s2 ? (P0 * (s2 - m)) / (s2 - s1) : 0; t72 -= P * (s[i] - s[i - 1]); }
      T[i] = Math.pow(t72, 1 / 3.5);
    }
    const z = () => new Float64Array(N);
    const prof: LegProfile = { s, area, n: z(), v: z(), T, Ti: T, p: z(), nn: z(), pImpurity: z(), pHydrogen: z(), sIz: z(), sRec: z(), sMol: z(), sMar: z(), pMol: z() };
    const f = conductionFront(prof, L);
    expect(f.peak).toBeGreaterThan(L - s2 - 0.1);
    expect(f.peak).toBeLessThan(L - s1 + 0.1);
    expect(f.hi - f.lo).toBeCloseTo(10, 0);
    expect(f.lo).toBeGreaterThanOrEqual(L - s2 - 0.1);
    expect(f.hi).toBeLessThanOrEqual(L - s1 + 0.1);
  });
});
