import { describe, expect, it } from "vitest";
import { iso6346CheckDigit, MeshBuilder, box, buildBvh, intersect, shippingContainer, bounds, cylinder, corrugation, triangulate, type Mesh } from "../../src/geometry/index.js";

function brute(m: Mesh, o: number[], d: number[]): number {
  let best = Infinity;
  const P = m.positions, I = m.indices;
  for (let t = 0; t < I.length / 3; t++) {
    const a = [0, 1, 2].map((k) => P[3 * I[3 * t]! + k]!), b = [0, 1, 2].map((k) => P[3 * I[3 * t + 1]! + k]!), c = [0, 1, 2].map((k) => P[3 * I[3 * t + 2]! + k]!);
    const e1 = b.map((v, k) => v - a[k]!), e2 = c.map((v, k) => v - a[k]!);
    const p = [d[1]! * e2[2]! - d[2]! * e2[1]!, d[2]! * e2[0]! - d[0]! * e2[2]!, d[0]! * e2[1]! - d[1]! * e2[0]!];
    const det = e1[0]! * p[0]! + e1[1]! * p[1]! + e1[2]! * p[2]!;
    if (Math.abs(det) < 1e-12) continue;
    const s = o.map((v, k) => v - a[k]!);
    const u = (s[0]! * p[0]! + s[1]! * p[1]! + s[2]! * p[2]!) / det;
    const q = [s[1]! * e1[2]! - s[2]! * e1[1]!, s[2]! * e1[0]! - s[0]! * e1[2]!, s[0]! * e1[1]! - s[1]! * e1[0]!];
    const v = (d[0]! * q[0]! + d[1]! * q[1]! + d[2]! * q[2]!) / det;
    const tt = (e2[0]! * q[0]! + e2[1]! * q[1]! + e2[2]! * q[2]!) / det;
    if (u >= 0 && v >= 0 && u + v <= 1 && tt > 1e-5 && tt < best) best = tt;
  }
  return best;
}

describe("geometry", () => {
  it("BVH hits match brute force", () => {
    const b = new MeshBuilder();
    for (let i = 0; i < 40; i++) box(b, [i * 0.3, 0, (i % 7) * 0.2], [i * 0.3 + 0.2, 0.1 + (i % 5) * 0.1, (i % 7) * 0.2 + 0.15], 0.01);
    b.translate(2, 0.5, 0);
    cylinder(b, 0.2, 0, 1, 12);
    const m = b.build();
    const bvh = buildBvh(m);
    let s = 7;
    const r = () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296);
    for (let k = 0; k < 300; k++) {
      const o = [r() * 14 - 1, r() * 2 - 0.5, r() * 3 - 1.5];
      const d = [r() - 0.5, r() - 0.5, r() - 0.5];
      const l = Math.hypot(...d); d.forEach((v, i) => (d[i] = v / l));
      expect(intersect(m, bvh, o, d).t).toBeCloseTo(brute(m, o, d), 5);
    }
  });

  it("boxes face outwards, mirrored or not", () => {
    for (const mirror of [1, -1]) {
      const b = new MeshBuilder();
      b.scale(mirror, 1, 1);
      box(b, [-1, -1, -1], [1, 1, 1], 0.1);
      const m = b.build();
      for (let t = 0; t < m.indices.length / 3; t++) {
        const i = [0, 1, 2].map((k) => m.indices[3 * t + k]!);
        const p = i.map((v) => [0, 1, 2].map((k) => m.positions[3 * v + k]!));
        const e1 = p[1]!.map((v, k) => v - p[0]![k]!), e2 = p[2]!.map((v, k) => v - p[0]![k]!);
        const n = [e1[1]! * e2[2]! - e1[2]! * e2[1]!, e1[2]! * e2[0]! - e1[0]! * e2[2]!, e1[0]! * e2[1]! - e1[1]! * e2[0]!];
        const c = [0, 1, 2].map((k) => (p[0]![k]! + p[1]![k]! + p[2]![k]!) / 3);
        expect(n[0]! * c[0]! + n[1]! * c[1]! + n[2]! * c[2]!).toBeGreaterThan(0);
        // stored normals agree with the winding
        const sn = [0, 1, 2].map((k) => m.normals[3 * i[0]! + k]!);
        expect(sn[0]! * n[0]! + sn[1]! * n[1]! + sn[2]! * n[2]!).toBeGreaterThan(0);
      }
    }
  });

  it("corrugation keeps pitch and depth", () => {
    const p = corrugation(2.78, 0.278, 0.036, 0.072, 0.068);
    expect(p[0]![0]).toBe(0);
    expect(p[p.length - 1]![0]).toBeCloseTo(2.78);
    const ys = p.map((q) => q[1]);
    expect(Math.max(...ys) - Math.min(...ys)).toBeCloseTo(0.036);
  });

  it("ear clipping triangulates a channel section", () => {
    const t = triangulate([[0, 0], [1, 0], [1, 0.1], [0.1, 0.1], [0.1, 0.9], [1, 0.9], [1, 1], [0, 1]]);
    expect(t.length).toBe(3 * 6);
  });

  it("ISO 6346 check digits", () => {
    expect(iso6346CheckDigit("CSQU", "305438")).toBe(3);
  });

  it("the container fits the ISO 668 envelope", () => {
    for (const length of [20, 40] as const) {
      const m = shippingContainer({ length, seed: 3 });
      const { lo, hi } = bounds(m);
      const L = length === 20 ? 6.058 : 12.192;
      expect(hi[0] - lo[0]).toBeLessThanOrEqual(L + 1e-3);
      expect(hi[0] - lo[0]).toBeGreaterThan(L - 0.01);
      expect(hi[2] - lo[2]).toBeLessThanOrEqual(2.438 + 1e-3);
      expect(hi[1]).toBeLessThanOrEqual(2.591 + 1e-3);
      expect(lo[1]).toBeGreaterThanOrEqual(-1e-3);
    }
  });
});
