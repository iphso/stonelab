import { describe, expect, it } from "vitest";
import { unitCubeVertices } from "../src/render/geometry.js";

function sub(a: number[], b: number[]): [number, number, number] {
  return [a[0]! - b[0]!, a[1]! - b[1]!, a[2]! - b[2]!];
}

function cross(a: [number, number, number], b: [number, number, number]): [number, number, number] {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

describe("unitCubeVertices", () => {
  const vertices = unitCubeVertices();

  it("produces 12 triangles (36 vertices, 108 floats) inside [0,1]^3", () => {
    expect(vertices.length).toBe(36 * 3);
    for (let i = 0; i < vertices.length; i++) {
      expect(vertices[i]).toBeGreaterThanOrEqual(0);
      expect(vertices[i]).toBeLessThanOrEqual(1);
    }
  });

  it("every triangle winds counter-clockwise as seen from outside the cube", () => {
    // For a convex shape, a triangle's (p1-p0) x (p2-p0) points outward exactly
    // when it winds CCW as seen from the outside -- so it must point away from
    // the cube's center (0.5, 0.5, 0.5), the same fact renderer.ts's
    // `cullMode: "back"` relies on to keep only camera-facing faces.
    const center = [0.5, 0.5, 0.5];
    for (let tri = 0; tri < 12; tri++) {
      const base = tri * 9;
      const p0 = Array.from(vertices.slice(base, base + 3));
      const p1 = Array.from(vertices.slice(base + 3, base + 6));
      const p2 = Array.from(vertices.slice(base + 6, base + 9));
      const normal = cross(sub(p1, p0), sub(p2, p0));
      const outward = sub(p0, center);
      const dot = normal[0] * outward[0] + normal[1] * outward[1] + normal[2] * outward[2];
      expect(dot).toBeGreaterThan(0);
    }
  });
});
