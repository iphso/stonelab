import { describe, expect, it } from "vitest";
import { sheathFace } from "../../src/edge/leg1d";

// The sheath-entrance extrapolation must be smooth where prev = last: a kink there stalled Newton at the target cell of
// a cold, flat baffle tube (SPARC 2026-12-04), and the smoothed form must still give the old values away from the switch.
describe("sheathFace", () => {
  const old = (p: number, l: number) => (p > l ? 0.5 * (l + (l * l) / p) : l);
  it("matches the hard switch to w/4 relative, and closely away from it", () => {
    for (const [p, l] of [[2, 1], [1.2, 1], [1, 1], [0.8, 1], [1e20, 3e19], [3e19, 1e20]]) {
      expect(Math.abs(sheathFace(p, l) - old(p, l)) / l).toBeLessThanOrEqual(2.5e-4 + 1e-15);
    }
    expect(Math.abs(sheathFace(2, 1) - old(2, 1))).toBeLessThan(1e-6);
  });
  it("has a continuous derivative across prev = last", () => {
    const d = (p: number) => (sheathFace(p * (1 + 1e-9), 1) - sheathFace(p, 1)) / (p * 1e-9);
    let maxJump = 0;
    for (let x = 0.98; x < 1.02; x += 1e-5) maxJump = Math.max(maxJump, Math.abs(d(x + 1e-5) - d(x)));
    expect(maxJump).toBeLessThan(0.01);
  });
});
