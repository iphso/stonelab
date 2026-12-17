import { describe, expect, it } from "vitest";
import { BUILT_IN_MESHES, normalizeMesh, parseObj, parseStl, rotationMatrix, vertexNormals } from "../../src/fire/objects.js";

const tetraObj = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n";

describe("objects", () => {
  it("parses OBJ (polygons fanned, v/vt/vn and negative indices)", () => {
    const m = parseObj(tetraObj);
    expect(m.positions.length).toBe(12);
    expect(m.indices.length).toBe(12);
    const quad = parseObj("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1/1/1 2/2/2 3/3/3 -1/4/4\n");
    expect(Array.from(quad.indices)).toEqual([0, 1, 2, 0, 2, 3]);
  });

  it("parses ASCII and binary STL", () => {
    const ascii = new TextEncoder().encode("solid t\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid t\n");
    expect(parseStl(ascii.buffer as ArrayBuffer).positions.length).toBe(9);
    const bin = new ArrayBuffer(84 + 50);
    const dv = new DataView(bin);
    dv.setUint32(80, 1, true);
    [0, 0, 0, 1, 0, 0, 0, 1, 0].forEach((v, k) => dv.setFloat32(84 + 12 + k * 4, v, true));
    const m = parseStl(bin);
    expect(Array.from(m.positions)).toEqual([0, 0, 0, 1, 0, 0, 0, 1, 0]);
  });

  it("normalises to a centred box of largest extent 1", () => {
    const n = normalizeMesh(parseObj(tetraObj));
    expect(Math.max(...n.extent)).toBeCloseTo(1);
    for (let a = 0; a < 3; a++) {
      let lo = Infinity, hi = -Infinity;
      for (let i = a; i < n.positions.length; i += 3) { lo = Math.min(lo, n.positions[i]!); hi = Math.max(hi, n.positions[i]!); }
      expect(lo + hi).toBeCloseTo(0);
    }
  });

  it("built-in meshes are closed (every edge shared by two triangles) with unit normals", () => {
    for (const [name, make] of Object.entries(BUILT_IN_MESHES)) {
      const m = make(), edges = new Map<string, number>();
      // closed as geometry (the winding number's need): weld coincident vertices, skip the
      // degenerate triangles a pole makes
      const at = (i: number) => [0, 1, 2].map((k) => Math.round(m.positions[i * 3 + k]! * 1e5) || 0).join(","); // (|| 0: -0 is 0)
      for (let t = 0; t < m.indices.length; t += 3) {
        const v = [0, 1, 2].map((k) => at(m.indices[t + k]!));
        if (new Set(v).size < 3) continue;
        for (let k = 0; k < 3; k++) {
          const a = v[k]!, b = v[(k + 1) % 3]!;
          const key = a < b ? `${a}|${b}` : `${b}|${a}`;
          edges.set(key, (edges.get(key) ?? 0) + 1);
        }
      }
      expect([...edges.values()].every((c) => c === 2), `${name} closed`).toBe(true);
      const n = vertexNormals(m);
      for (let i = 0; i < n.length; i += 3) expect(Math.hypot(n[i]!, n[i + 1]!, n[i + 2]!)).toBeCloseTo(1);
    }
  });

  it("rotation matrices are orthonormal", () => {
    const R = rotationMatrix([0.3, -1.1, 2.0]);
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
      const d = R[0]![i]! * R[0]![j]! + R[1]![i]! * R[1]![j]! + R[2]![i]! * R[2]![j]!;
      expect(d).toBeCloseTo(i === j ? 1 : 0);
    }
  });
});
