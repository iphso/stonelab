import { describe, expect, it } from "vitest";
import { aerationOdds, meanCurvature, type AerationProbe, type AerationSettings } from "../../src/pathtrace/aeration.js";

type V3 = [number, number, number];
const V = 0.01; // the render voxel
const W = 3 * V; // how far the density's blur spreads either side of the surface (past the probes, so the finite differences see its slope)

// a blurred density: 1 deep inside, 0 outside, 0.5 at signed distance 0 (negative inside)
const blur = (sd: number) => Math.min(Math.max(0.5 - sd / (2 * W), 0), 1);
type Field = (p: V3) => number;
const ball = (c: V3, r: number): Field => (p) => blur(Math.hypot(p[0] - c[0], p[1] - c[1], p[2] - c[2]) - r);
const halfSpace = (n: V3): Field => (p) => blur(p[0] * n[0] + p[1] * n[1] + p[2] * n[2]);
const sheet = (n: V3, thick: number): Field => (p) => blur(Math.abs(p[0] * n[0] + p[1] * n[1] + p[2] * n[2]) - thick / 2);

const add = (a: V3, b: V3, k = 1): V3 => [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k];
const norm = (a: V3): V3 => {
  const l = Math.hypot(...a);
  return [a[0] / l, a[1] / l, a[2] / l];
};

// what aerSurf (pathtrace/liquid.ts) measures at a surface point p
function probe(f: Field, p: V3): AerationProbe {
  const e = 2 * V;
  const axes = [add(p, [e, 0, 0]), add(p, [-e, 0, 0]), add(p, [0, e, 0]), add(p, [0, -e, 0]), add(p, [0, 0, e]), add(p, [0, 0, -e])].map(f);
  const n = norm([-(axes[0]! - axes[1]!), -(axes[2]! - axes[3]!), -(axes[4]! - axes[5]!)]);
  const nIn = f(add(p, n, -e));
  return { inward: Math.max(nIn, f(add(p, n, -2 * e))), curvature: meanCurvature(f(p), axes, f(add(p, n, e)), nIn, V), speed: 0 };
}

const LOOK: AerationSettings = { aeration: 0.6, thin: 0.85, crest: 0.5, speed: 0 };
const TILTS: V3[] = [[0, 1, 0], norm([1, 1, 0]), norm([1, 1, 1]), norm([0.3, 1, -0.7])];

describe("aeration's gate", () => {
  it("measures a ball's mean curvature as 2v/R, convex positive", () => {
    for (const R of [0.05, 0.1, 0.2, 0.4]) {
      const k = probe(ball([0, 0, 0], R), [0, R, 0]).curvature;
      expect(Math.abs(k / ((2 * V) / R) - 1)).toBeLessThan(0.05);
    }
    // a hollow (the inside of a bowl) is concave
    const hollow: Field = (p) => 1 - ball([0, 0, 0], 0.1)(p);
    expect(probe(hollow, [0.1, 0, 0]).curvature).toBeLessThan(-0.15);
  });

  it("leaves solid water dark however its surface is tilted (the axis test flecked it white)", () => {
    for (const n of TILTS) {
      const pr = probe(halfSpace(n), [0, 0, 0]);
      expect(pr.inward).toBeGreaterThan(0.95);
      expect(Math.abs(pr.curvature)).toBeLessThan(1e-3);
      expect(aerationOdds(LOOK, pr)).toBe(0);
    }
  });

  it("whitens thin sheets, whatever their tilt", () => {
    for (const n of TILTS) {
      const pr = probe(sheet(n, 2 * V), add([0, 0, 0], n, V));
      expect(pr.inward).toBeLessThan(0.6);
      expect(aerationOdds(LOOK, pr)).toBeCloseTo(0.6, 6);
    }
  });

  it("whitens tight crests and leaves broad swells dark", () => {
    const tight = probe(ball([0, 0, 0], 0.03), [0, 0.03, 0]); // a 1.5 m crest at 1:50
    const broad = probe(ball([0, 0, 0], 0.3), [0, 0.3, 0]);
    expect(aerationOdds({ ...LOOK, thin: 0.3 }, tight)).toBeCloseTo(0.6, 6);
    expect(aerationOdds(LOOK, broad)).toBe(0);
    // no crest term: by thinness alone
    expect(aerationOdds({ ...LOOK, thin: 0.3, crest: 0 }, tight)).toBe(0);
  });

  it("gates by speed, and off is off", () => {
    const pr = probe(sheet([0, 1, 0], 2 * V), [0, V, 0]);
    expect(aerationOdds({ ...LOOK, speed: 1 }, { ...pr, speed: 0.5 })).toBe(0);
    expect(aerationOdds({ ...LOOK, speed: 1 }, { ...pr, speed: 2 })).toBeCloseTo(0.6, 6);
    expect(aerationOdds({ ...LOOK, aeration: 0 }, pr)).toBe(0);
    // thin band >= 1: speed alone
    expect(aerationOdds({ ...LOOK, thin: 1 }, probe(halfSpace([0, 1, 0]), [0, 0, 0]))).toBeCloseTo(0.6, 6);
  });
});
