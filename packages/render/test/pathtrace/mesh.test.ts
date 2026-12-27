import { describe, expect, it } from "vitest";
import { DebrisSet, MeshScene, prepareMesh, topSpeed } from "../../src/pathtrace/mesh.js";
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

describe("mesh instance scale", () => {
  it("maps the world into a scaled, turned instance's object frame, and bounds it in the world", () => {
    const b = prepareMesh(tri(), false);
    const k = 0.02, at: [number, number, number] = [7, 0.42, 1.5], yaw = 90;
    const s = MeshScene.assemble([{ built: b, at, yaw, params: [], scale: k }]);
    const rows = [0, 1, 2].map((r) => [...s.inst.slice(12 + 4 * r, 16 + 4 * r)]);
    const toObj = (p: number[], w: number) => rows.map((r) => r[0]! * p[0]! + r[1]! * p[1]! + r[2]! * p[2]! + r[3]! * w);
    // object (2, 1, 0) -> world: k R_y(90) p + at = (7, 0.44, 1.46)
    const world = [at[0] + k * 0, at[1] + k * 1, at[2] - k * 2];
    const o = toObj(world, 1);
    expect(o[0]).toBeCloseTo(2, 4);
    expect(o[1]).toBeCloseTo(1, 4);
    expect(o[2]).toBeCloseTo(0, 4);
    // a direction keeps its ray parameter: world (0, k, 0) is object (0, 1, 0)
    expect(toObj([0, k, 0], 0)[1]).toBeCloseTo(1, 5);
    // world bounds: the triangle spans 1..2 m of object x, so 0.02 m of world z
    const lo = [...s.inst.slice(4, 7)], hi = [...s.inst.slice(8, 11)];
    expect(hi[2]! - lo[2]!).toBeCloseTo(k * 1, 5);
    expect(hi[1]! - lo[1]!).toBeCloseTo(k * 1, 5);
  });
});

describe("debris placement", () => {
  it("puts each piece's box centre on its body's centre, turned by its body", () => {
    const k = 0.02;
    const set = new DebrisSet([{ body: 0, kind: "container", color: [0.3, 0.1, 0.1], seed: 0 }, { body: 1, kind: "car", color: [0.5, 0.5, 0.5], seed: 1 }], k);
    const s = Math.SQRT1_2;
    const poses = [{ p: [7, 0.5, 1], q: [0, 0, 0, 1] }, { p: [8, 0.45, 2], q: [s, 0, 0, s] }];
    const [box, car] = set.place((i) => poses[i]!);
    // container upright: its origin (the footprint's centre on the ground) half its height below the body
    expect(box!.at[1]).toBeCloseTo(0.5 - k * 2.591 / 2, 6);
    expect(box!.scale).toBe(k);
    // car turned 90 degrees about x: its up (y) now along z, so its origin lies off the body along -z
    expect(car!.at[0]).toBeCloseTo(8, 6);
    expect(car!.at[1]).toBeCloseTo(0.45, 6);
    expect(car!.at[2]).toBeCloseTo(2 - k * 0.75, 6);
  });
});


describe("the set dressing's buildings", () => {
  it("are drawn where the sim's solids for them are: walls on the solid's faces, the parapet's top on the dressing's top", async () => {
    const { tsunami, DRESSED_BUILDING } = await import("@stonelab/physics/liquid/scene");
    const { solidField } = await import("@stonelab/physics/liquid/solids");
    const { dressingPlacements } = await import("../../src/pathtrace/mesh.js");
    const s = tsunami(94);
    const d = s.dressing!;
    const k = d.scale;
    const sdf = solidField(s.solid).sdf;
    // the first on the waterfront, one turned (yaw 90), the last of the middle row (the back row runs on into a plain box)
    const picks = [0, d.buildings!.findIndex((b) => b.yaw === 90), d.buildings!.map((b) => b.footprint[2] < 9.5).lastIndexOf(true)];
    const buildings = picks.map((i) => d.buildings![i]!);
    const placed = dressingPlacements({ scale: k, buildings });
    placed.forEach((p, i) => {
      const bd = buildings[i]!;
      const H = p.params[7]!;
      expect(bd.base + k * (H + 1.25)).toBeCloseTo(bd.top, 6);
      // the brick walls' outer faces between the plinth and the cornice, in the scene
      const { positions: pos, indices, materials } = p.built.mesh;
      const brick = new Uint8Array(pos.length / 3);
      for (let t = 0; t < materials.length; t++) if (materials[t] === 8) for (let j = 0; j < 3; j++) brick[indices[3 * t + j]!] = 1;
      const a = (p.yaw * Math.PI) / 180, c = Math.cos(a), sn = Math.sin(a);
      const lo = [Infinity, Infinity], hi = [-Infinity, -Infinity];
      for (let v = 0; v < pos.length; v += 3) {
        if (!brick[v / 3] || pos[v + 1]! < 1 || pos[v + 1]! > H - 0.01) continue;
        const x = p.at[0] + k * (c * pos[v]! + sn * pos[v + 2]!), z = p.at[2] + k * (-sn * pos[v]! + c * pos[v + 2]!);
        lo[0] = Math.min(lo[0]!, x); hi[0] = Math.max(hi[0]!, x); lo[1] = Math.min(lo[1]!, z); hi[1] = Math.max(hi[1]!, z);
      }
      const o = DRESSED_BUILDING.outset * k;
      expect(lo[0]! / k).toBeCloseTo((bd.footprint[0] - o) / k, 2);
      expect(hi[0]! / k).toBeCloseTo((bd.footprint[2] + o) / k, 2);
      // (across, the solid runs on past the tank's sides; where drawn, the walls are its faces)
      const midY = (bd.base + bd.top) / 2, midX = (bd.footprint[0] + bd.footprint[2]) / 2, midZ = (lo[1]! + hi[1]!) / 2;
      const eps = 0.1 * k;
      // (open outside a face unless the next building along the block stands against it: a party wall)
      const neighbour = (x: number, z: number) => d.buildings!.some((b) => b !== bd && x > b.footprint[0] - o && x < b.footprint[2] + o && z > b.footprint[1] - o && z < b.footprint[3] + o);
      for (const [x, z] of [[lo[0]!, midZ], [hi[0]!, midZ]] as const) {
        const out = Math.sign(x - midX);
        if (!neighbour(x + out * eps, z)) expect(sdf([x + out * eps, midY, z])).toBeGreaterThan(0);
        expect(sdf([x - out * eps, midY, z])).toBeLessThan(0);
      }
      for (const z of [lo[1]!, hi[1]!]) {
        if (z < 0.01 || z > s.domain[2] - 0.01) continue;
        const out = Math.sign(z - midZ);
        if (!neighbour(midX, z + out * eps)) expect(sdf([midX, midY, z + out * eps])).toBeGreaterThan(0);
        expect(sdf([midX, midY, z - out * eps])).toBeLessThan(0);
      }
      // the roof (1 m under the parapet's top, building.ts) is the solid's top; the parapet stands round it
      const roof = bd.top - DRESSED_BUILDING.roofDrop * k;
      expect(sdf([midX, roof + eps, midZ])).toBeGreaterThan(0);
      expect(sdf([midX, roof - eps, midZ])).toBeLessThan(0);
      expect(sdf([lo[0]! + eps, (roof + bd.top) / 2, midZ])).toBeLessThan(0);
    });
  }, 120_000);
});
