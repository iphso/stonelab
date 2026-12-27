// bluffBodies: rounded obstacles are found and sized in cells; square posts, fins along the flow and the
// walls of the domain are not.
import { describe, expect, it } from "vitest";
import { Grid3, uniformFaces } from "../../src/coldplate/grid";
import { bluffBodies } from "../../src/coldplate/resolution";

const grid = new Grid3(uniformFaces(0, 80, 80), uniformFaces(0, 60, 60), uniformFaces(0, 6, 6));
const solid = (f: (x: number, y: number, z: number) => boolean) => (c: number) => {
  const i = c % grid.nx, j = Math.floor(c / grid.nx) % grid.ny, k = Math.floor(c / (grid.nx * grid.ny));
  return !f(grid.xc[i]!, grid.yc[j]!, grid.zc[k]!);
};
// Floor and lid (z layers 0 and 5) are solid, so obstacles only show up as islands in z planes.
const plate = (inside: (x: number, y: number) => boolean) => solid((x, y, z) => z < 1 || z > 5 || inside(x, y));

describe("bluffBodies", () => {
  it("sizes round pins by their diameter in cells", () => {
    const r = bluffBodies(grid, plate((x, y) => Math.hypot(x - 20, y - 30) < 6 || Math.hypot(x - 50, y - 30) < 6));
    expect(r.count).toBe(8); // 2 pins x 4 fluid layers
    expect(r.medianCells).toBeGreaterThan(11);
    expect(r.medianCells).toBeLessThan(13);
  });
  it("ignores square posts, fins along the flow and an empty channel", () => {
    expect(bluffBodies(grid, plate((x, y) => Math.abs(x - 40) < 6 && Math.abs(y - 30) < 6)).count).toBe(0);
    expect(bluffBodies(grid, plate((x, y) => x > 10 && x < 70 && Math.abs(y - 30) < 1.5)).count).toBe(0);
    expect(bluffBodies(grid, plate(() => false)).count).toBe(0);
  });
});
