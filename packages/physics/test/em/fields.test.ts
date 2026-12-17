import { describe, expect, it } from "vitest";
import { cellFields } from "../../src/em/fields.js";
import { nodeCount, nodeIndex } from "../../src/em/yee.js";

describe("cellFields", () => {
  it("puts uniform E and H at every cell centre and crosses them", () => {
    const dims = [3, 2, 4] as const;
    const e = new Float32Array(nodeCount(dims) * 4);
    const h = new Float32Array(nodeCount(dims) * 4);
    for (let n = 0; n < nodeCount(dims); n++) {
      e.set([0, 2, 0, 0], n * 4); // E along y
      h.set([0, 0, 3, 0], n * 4); // H along z
    }
    const f = cellFields(dims, e, h);
    for (let c = 0; c < 3 * 2 * 4; c++) {
      expect(Array.from(f.e.subarray(c * 3, c * 3 + 3))).toEqual([0, 2, 0]);
      // S = E x H = y x z = +x, magnitude 6
      expect(Array.from(f.s.subarray(c * 3, c * 3 + 3))).toEqual([6, 0, 0]);
    }
  });

  it("averages a cell's own edges and faces, not its neighbours'", () => {
    const dims = [2, 2, 2] as const;
    const e = new Float32Array(nodeCount(dims) * 4);
    const h = new Float32Array(nodeCount(dims) * 4);
    e[nodeIndex(dims, 0, 1, 1) * 4] = 4; // one of cell (0,0,0)'s x edges: (i, j+1, k+1)
    h[nodeIndex(dims, 1, 0, 0) * 4] = 2; // cell (0,0,0)'s +x face
    const f = cellFields(dims, e, h);
    expect(f.e[0]).toBe(1);
    expect(f.h[0]).toBe(1);
    // cell (1,1,1) shares that edge's node but not the edge
    expect(f.e[(1 + 2 * (1 + 2 * 1)) * 3]).toBe(0);
  });
});
