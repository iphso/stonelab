import { describe, expect, it } from "vitest";
import { MeshScene, prepareMesh, topSpeed } from "../../src/pathtrace/mesh.js";
import type { Mesh } from "../../src/geometry/mesh.js";

const tri = (motion?: number[]): Mesh => ({
  positions: new Float32Array([1, 0, 0, 2, 0, 0, 1, 1, 0]),
  normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
  indices: new Uint32Array([0, 1, 2]),
  materials: new Float32Array([0]),
  wear: new Float32Array(3),
  cavity: new Float32Array(3),
  ...(motion ? { motion: new Float32Array(motion) } : {}),
}) as unknown as Mesh;

describe("mesh motion blur", () => {
  it("bounds how fast a moving mesh's vertices go: a + w x p at the fastest corner", () => {
    expect(topSpeed(tri())).toBe(0);
    // 3 m/s along x and a turn of 2 rad/s about z: (2, 0, 0) goes at (3, 4, 0)
    expect(topSpeed(tri([3, 0, 0, 0, 0, 2]))).toBeCloseTo(5, 5);
  });
  it("marks the moving instances and their top speed in the header, still ones not", () => {
    const still = prepareMesh(tri(), false), moving = prepareMesh(tri([3, 0, 0, 0, 0, 2]), false);
    const s = MeshScene.assemble([
      { built: still, at: [0, 0, 0], yaw: 0, params: [] },
      { built: moving, at: [5, 0, 0], yaw: 30, params: [] },
    ]);
    expect([...s.inst.slice(0, 3)]).toEqual([2, 2, Math.fround(moving.speed)]);
  });
});
